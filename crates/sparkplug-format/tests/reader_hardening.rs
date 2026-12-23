//! What a reader does with a file that no converter here wrote, and what a load that fails leaves behind
//! (WEIGHT_FORMAT.md §3, §7.4, §9): sections of a later version, an index that contradicts itself, a
//! device that gives up in the middle, ids and dimensions that overflow. CPU only, tiny fixture.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::backend::{Backend, Buf, BufSlice, Dev, DeviceCaps, GraphId, KernelCall, MemClass, SpkDeviceInfo, StreamRead};
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::checksum::{blake3, crc32c};
use sparkplug_format::convert::inventory::{tensors, Dims, Planned};
use sparkplug_format::fixture::{self, muse, wide, Unsealed};
use sparkplug_format::header::{FileFooter, FileHeader};
use sparkplug_format::image::{desc, ImageBuilder};
use sparkplug_format::reader::{MlockPolicy, OpenOptions};
use sparkplug_format::tables::{SectionEntry, SectionKind};
use sparkplug_format::toktab::{IdLayout, Special, TokTab};
use sparkplug_format::{tokenizer_json, verify, Artifact, FormatError, MemStore, MmapStore, ResidencyPolicy, Tekken};

fn tiny(dir: &Path) -> PathBuf {
    fixture::build_artifact(dir, 7, RecipeId::W25_INT4_MXFP8).unwrap().1.output
}

fn write(dir: &Path, bytes: &[u8]) -> PathBuf {
    let p = dir.join("changed.splug");
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Seals an index that was changed in place: `index_blake3`, the header's CRC and the footer.
fn reseal(b: &mut [u8]) {
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    let (payload, footer) = (u64_at(b, 96), u64_at(b, 216));
    let index = blake3(&b[4096..payload]);
    b[128..160].copy_from_slice(&index);
    let crc = crc32c(&b[..252]).to_le_bytes();
    b[252..256].copy_from_slice(&crc);
    b[footer + 16..footer + 20].copy_from_slice(&crc);
    let crc = crc32c(&b[footer..footer + 20]).to_le_bytes();
    b[footer + 20..footer + 24].copy_from_slice(&crc);
    b.copy_within(160..192, footer + 24);
}

/// Every reader there is refuses the file, for the same reason: the converter's, the one in memory, the
/// serving path, and `verify`.
fn refused(dir: &Path, bytes: &[u8]) -> String {
    let p = write(dir, bytes);
    let e = Artifact::open(&p).map(|_| ()).expect_err("`Artifact::open` took it");
    assert_eq!(MemStore::from_bytes(bytes).map(|_| ()), Err(e.clone()));
    assert_eq!(MmapStore::open(&p, ResidencyPolicy::Auto).map(|_| ()), Err(e.clone()));
    assert_eq!(verify(&p, None).map(|_| ()), Err(e.clone()));
    match e {
        FormatError::Invalid(m) => m,
        e => panic!("not an invalid artifact: {e}"),
    }
}

// ---------------------------------------------------------------- sections of a later version

/// A section kind that this version does not know.
const LATER: u32 = 99;

/// `u` with one more section, which holds `content` from `offset` on.
fn with_section(mut u: Unsealed, kind: u32, offset: u64, content: &[u8]) -> Unsealed {
    u.bytes[offset as usize..][..content.len()].copy_from_slice(content);
    u.sections.push(SectionEntry { kind, index: 0, offset, bytes: content.len() as u64, crc32c: 0, flags: 0, blake3: [0; 32] });
    u
}

/// `u` with `n` more bytes before its footer.
fn longer(mut u: Unsealed, n: u64) -> Unsealed {
    let at = u.header.footer_offset as usize;
    u.bytes.splice(at..at, std::iter::repeat_n(0, n as usize));
    u.header.footer_offset += n;
    u.header.file_bytes += n;
    u
}

fn find(u: &Unsealed, kind: SectionKind) -> SectionEntry {
    u.sections.iter().find(|s| s.kind() == Some(kind)).unwrap().clone()
}

fn end(s: &SectionEntry) -> u64 {
    s.offset + s.bytes
}

/// The first byte after the last metadata blob. Nothing is stored from there to the payload.
fn index_end(u: &Unsealed) -> u64 {
    u.sections.iter().filter(|s| s.kind().unwrap().is_meta()).map(end).max().unwrap()
}

/// The file with `payload_blake3` over the digests of all sections in the payload, as a writer makes it that
/// knows them all. `Unsealed::seal` counts in the sections of this version alone.
fn sealed_by_a_later_version(mut b: Vec<u8>) -> Vec<u8> {
    let art = MemStore::from_bytes(&b).unwrap().artifact().clone();
    let digests: Vec<u8> = art.sections.iter().filter(|s| s.offset >= art.header.payload_offset).flat_map(|s| s.blake3).collect();
    b[160..192].copy_from_slice(&blake3(&digests));
    reseal(&mut b);
    b
}

/// §3.1: a reader ignores a section it does not know. It asks nothing of its place but that the bytes are
/// there and no other section's, and a file with one serves and verifies as it does without.
#[test]
fn a_section_of_an_unknown_kind_is_ignored_wherever_it_lies() {
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let good = Unsealed::read(&path).unwrap();
    let plain = MmapStore::open(&path, ResidencyPolicy::Auto).unwrap();
    let (hashed, checked) = (plain.verify_payload().unwrap(), verify(&path, None).unwrap());

    let (trunk, head) = (find(&good, SectionKind::Trunk), find(&good, SectionKind::Head));
    let (index, payload) = (index_end(&good), end(&trunk));
    let last = good.sections.iter().map(end).max().unwrap();
    assert!(head.offset - payload > 3 * 4096 && good.header.payload_offset - index > 3 * 4096, "the fixture has room between its sections");
    let content: Vec<u8> = (0..5000).map(|i| (i % 251) as u8 + 1).collect();
    let page = |x: u64| x.next_multiple_of(4096);
    let long = longer(good.clone(), 4 << 20);
    let cases: [(&str, &Unsealed, u64, &[u8]); 9] = [
        ("in the index region, on a page", &good, page(index), &content),
        ("in the index region, on any byte", &good, page(index) + 4097, &content),
        ("up to the payload", &good, good.header.payload_offset - 5000, &content),
        ("between two payload sections, on a page", &good, page(payload), &content),
        ("between two payload sections, right after the first", &good, payload, &content),
        ("all there is between two payload sections", &good, payload, &vec![7; (head.offset - payload) as usize]),
        ("after the last section, on any byte", &long, last + 333, &content),
        ("after the last section, on 2 MiB", &long, last.next_multiple_of(2 << 20), &content),
        ("empty, inside another", &good, trunk.offset + 4096, &[]),
    ];
    for (what, u, offset, content) in cases {
        let sealed = with_section(u.clone(), LATER, offset, content).seal();
        // Whatever a later version means by the digest of such a section, it is not for this one to judge.
        let mut other = sealed.clone();
        other[offset as usize] ^= content.len().min(1) as u8;
        reseal(&mut other);
        let writers = [("this version's digest", sealed.clone()), ("a later version's digest", sealed_by_a_later_version(sealed)), ("other content", other)];
        for (writer, bytes) in writers {
            let what = format!("{what}, {writer}");
            let p = write(dir.path(), &bytes);
            let (art, _) = Artifact::open(&p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let added = art.sections.last().unwrap();
            assert_eq!((art.sections.len(), added.kind, added.offset), (good.sections.len() + 1, LATER, offset), "{what}: it is listed");
            assert_eq!(MemStore::from_bytes(&bytes).unwrap().tensors(), plain.tensors(), "{what}");

            let checking = OpenOptions { verify_payload: true, ..OpenOptions::default() };
            let store = MmapStore::open_with(&p, checking).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(store.verify_payload().unwrap(), hashed, "{what}");
            assert_eq!(store.section_ranges().len(), plain.section_ranges().len(), "{what}: no tier makes it resident");
            for t in plain.tensors() {
                let layer = (t.layer != LAYER_GLOBAL).then_some(t.layer);
                let (a, b) = (plain.tensor(t.role().unwrap(), layer).unwrap(), store.tensor(t.role().unwrap(), layer).unwrap());
                assert!(a.desc == b.desc && a.host == b.host, "{what}: {}", t.name);
            }
            for kind in [MetaKind::Params, MetaKind::TokenizerJson, MetaKind::TokTab, MetaKind::Provenance] {
                assert_eq!(store.metadata(kind), plain.metadata(kind), "{what}: {kind:?}");
            }
            let report = verify(&p, None).unwrap_or_else(|e| panic!("{what}: verify: {e}"));
            assert_eq!((report.tensors, report.sections, report.unknown), (checked.tensors, checked.sections + 1, vec![]), "{what}");
        }
    }
}

/// What lies beside a section of an unknown kind is padding as before, and so is the rest of the file.
#[test]
fn padding_around_a_section_of_an_unknown_kind_is_still_checked() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let (trunk, index) = (find(&good, SectionKind::Trunk), index_end(&good).next_multiple_of(4096));
    for (at, region) in [(index + 4096, "the index region"), (end(&trunk) + 4096, "inter-section padding")] {
        let u = with_section(good.clone(), LATER, at, &[9; 100]);
        verify(&write(dir.path(), &u.clone().seal()), None).unwrap();
        for stray in [at - 1, at + 100] {
            let mut u = u.clone();
            u.bytes[stray as usize] = 1;
            let p = write(dir.path(), &u.seal());
            MmapStore::open(&p, ResidencyPolicy::Auto).unwrap();
            let e = verify(&p, None).unwrap_err();
            assert!(matches!(&e, FormatError::Invalid(m) if m.contains("non-zero padding") && m.contains(region)), "{e}");
        }
    }
    // The digest of the payload is neither of the two that there are.
    let mut b = with_section(good, LATER, end(&trunk), &[9; 100]).seal();
    b[170] ^= 1;
    reseal(&mut b);
    let p = write(dir.path(), &b);
    assert_eq!(verify(&p, None), Err(FormatError::Checksum("payload_blake3".into())));
    assert_eq!(MmapStore::open(&p, ResidencyPolicy::Auto).unwrap().verify_payload(), Err(FormatError::Checksum("payload_blake3".into())));
}

/// Ignored is not unchecked: a section of an unknown kind has its bytes inside the file, on one side of the
/// payload's start, and to itself.
#[test]
fn a_section_of_an_unknown_kind_that_is_out_of_bounds_or_overlaps_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let (trunk, params) = (find(&good, SectionKind::Trunk), find(&good, SectionKind::MetaParams));
    let (payload, footer, n) = (good.header.payload_offset, good.header.footer_offset, good.sections.len());
    let sealed = with_section(good.clone(), LATER, end(&trunk), &[9; 100]).seal();
    let entry = good.header.section_table_offset as usize + 64 * n;
    let cases = [
        ("past the footer", footer - 8, 16, format!("section {n}: offset {} / bytes 16", footer - 8)),
        ("all of it past the end of the file", footer + (1 << 30), 16, format!("section {n}: offset")),
        ("bytes that wrap around", u64::MAX - 8, 16, format!("section {n}: offset + bytes overflows")),
        ("bytes that wrap around to its own start", end(&trunk), u64::MAX, format!("section {n}: offset + bytes overflows")),
        ("in the header page", 1000, 16, format!("section {n} (kind 99) lies neither in the index region nor in the payload")),
        ("across the payload's start", payload - 8, 16, format!("section {n} (kind 99) lies neither in the index region nor in the payload")),
        ("over the first bytes of the trunk", trunk.offset, 16, format!("section {n} (kind 99) overlaps section 4 (TRUNK)")),
        ("inside the trunk", trunk.offset + 12_345, 1, format!("section {n} (kind 99) overlaps section 4 (TRUNK)")),
        ("over the last byte of the trunk", end(&trunk) - 1, 16, format!("section {n} (kind 99) overlaps section 4 (TRUNK)")),
        ("inside the parameters", params.offset + 10, 16, format!("section {n} (kind 99) overlaps section 0 (META_PARAMS)")),
    ];
    for (what, offset, bytes, says) in cases {
        let mut b = sealed.clone();
        b[entry + 8..entry + 16].copy_from_slice(&u64::to_le_bytes(offset));
        b[entry + 16..entry + 24].copy_from_slice(&u64::to_le_bytes(bytes));
        reseal(&mut b);
        let m = refused(dir.path(), &b);
        assert!(m.starts_with(&says), "{what}: {m}");
    }
    let twice = with_section(with_section(good, LATER, end(&trunk), &[9; 100]), LATER + 1, end(&trunk) + 99, &[9; 100]);
    assert_eq!(refused(dir.path(), &twice.seal()), format!("section {} (kind 100) overlaps section {n} (kind 99)", n + 1));
}

/// A tensor in such a section has a role of a later version, or the inventory refuses it. `verify` names it
/// and says that its checksum agrees, so it has looked.
#[test]
fn verify_checks_the_checksum_of_a_tensor_in_a_section_of_an_unknown_kind() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let at = end(&find(&good, SectionKind::Trunk)).next_multiple_of(4096);
    let mut u = with_section(good, LATER, at, &[9; 100]);
    let (section_index, i) = (u.sections.len() as u16 - 1, u.tensors.partition_point(|t| t.offset < at));
    let like = u.tensors.iter().find(|t| t.name == "final.norm").unwrap().clone();
    let later = TensorDesc { name: "later".into(), role: 0x0099, section_index, offset: at, bytes: 100, shape: [50, 0, 0, 0], stride_bytes: 100, ..like };
    u.tensors.insert(i, later);
    u.header.string_table_bytes += "later\0".len() as u64;
    let mut b = u.seal();
    let p = write(dir.path(), &b);
    assert_eq!(verify(&p, None).unwrap().unknown, ["later"]);
    b[at as usize + 50] ^= 1;
    let p = write(dir.path(), &b);
    assert_eq!(verify(&p, None), Err(FormatError::Checksum("tensor later CRC32C".into())));
    MmapStore::open(&p, ResidencyPolicy::Auto).unwrap();
}

// ---------------------------------------------------------------- an index that contradicts itself

/// Which of the two is the model? One reader took the first and another program may take the last.
#[test]
fn a_second_section_of_a_metadata_kind_is_refused_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let (free, n) = (index_end(&good).next_multiple_of(4096), good.sections.len());
    for kind in [SectionKind::MetaParams, SectionKind::MetaTokenizerJson, SectionKind::MetaTokTab, SectionKind::MetaProvenance] {
        let first = good.sections.iter().position(|s| s.kind() == Some(kind)).unwrap();
        let blob = good.bytes[good.sections[first].offset as usize..][..good.sections[first].bytes as usize].to_vec();
        let says = format!("duplicate {}: sections {first} and {n}", kind.name());
        assert_eq!(refused(dir.path(), &with_section(good.clone(), kind as u32, free, &blob).seal()), says);
        // An empty one is a second one too.
        assert_eq!(refused(dir.path(), &with_section(good.clone(), kind as u32, free, &[]).seal()), says);
    }
    // Other parameters than the first ones, before them in the file and after them in the table.
    let mut u = good.clone();
    let i = u.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaParams)).unwrap();
    let old = u.sections[i].clone();
    let params = u.bytes[old.offset as usize..][..old.bytes as usize].to_vec();
    let other = String::from_utf8(params.clone()).unwrap().replace("\"n_layers\": 1", "\"n_layers\": 0");
    assert_ne!(other.as_bytes(), params, "the fixture's parameters say that there is a drafter");
    u.bytes[free as usize..][..params.len()].copy_from_slice(&params);
    u.sections[i].offset = free;
    let m = refused(dir.path(), &with_section(u, SectionKind::MetaParams as u32, old.offset, other.as_bytes()).seal());
    assert_eq!(m, format!("duplicate META_PARAMS: sections {i} and {n}"));
}

/// The tensors are all in their sections and none overlaps another, and every checksum agrees: what is
/// wrong is that a byte belongs to two sections. Only `verify` looked, after a load had copied it twice.
#[test]
fn sections_that_overlap_are_refused_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let at = |kind: SectionKind| good.sections.iter().position(|s| s.kind() == Some(kind)).unwrap();
    let [params, trunk, head, mtp, embed, experts] =
        [SectionKind::MetaParams, SectionKind::Trunk, SectionKind::Head, SectionKind::Mtp, SectionKind::Embed, SectionKind::Experts].map(at);
    let (first, second) = (&good.sections[trunk], &good.sections[head]);
    // Up to the next one is no overlap.
    let mut u = good.clone();
    u.sections[trunk].bytes = second.offset - first.offset;
    MmapStore::open(&write(dir.path(), &u.seal()), ResidencyPolicy::Auto).unwrap();

    type Change = Box<dyn Fn(&mut Unsealed)>;
    let reach = |i: usize, to: u64| -> Change { Box::new(move |u| u.sections[i].bytes = to - u.sections[i].offset) };
    let from = |i: usize, start: u64| -> Change {
        Box::new(move |u| {
            let end = u.sections[i].offset + u.sections[i].bytes;
            (u.sections[i].offset, u.sections[i].bytes) = (start, end - start);
        })
    };
    let again = |i: usize| -> Change { Box::new(move |u| u.sections.push(SectionEntry { index: 7, ..u.sections[i].clone() })) };
    let cases: [(&str, Change, String); 6] = [
        ("one byte", reach(trunk, second.offset + 1), format!("section {head} (HEAD) overlaps section {trunk} (TRUNK)")),
        ("one over the next two", reach(head, good.sections[embed].offset + 1), format!("section {mtp} (MTP) overlaps section {head} (HEAD)")),
        ("the same start", from(experts, first.offset), format!("section {experts} (EXPERTS) overlaps section {trunk} (TRUNK)")),
        ("the last around the others", from(experts, second.offset), format!("section {experts} (EXPERTS) overlaps section {head} (HEAD)")),
        ("the same section twice", again(experts), format!("section {} (EXPERTS) overlaps section {experts} (EXPERTS)", good.sections.len())),
        (
            "two metadata sections",
            reach(params, good.sections[params + 1].offset + 1),
            "section 1 (META_TOKENIZER_JSON) overlaps section 0 (META_PARAMS)".into(),
        ),
    ];
    for (what, change, says) in cases {
        let mut u = good.clone();
        change(&mut u);
        assert_eq!(refused(dir.path(), &u.seal()), says, "{what}");
    }

    // An empty one of a kind that is known has a place all the same, and that is not inside another.
    let long = longer(good.clone(), 8 << 20);
    let (last, n) = (&good.sections[experts], good.sections.len());
    let empty = |offset: u64| {
        let mut u = long.clone();
        u.sections[experts].bytes = 6 << 20;
        u.sections.push(SectionEntry { kind: SectionKind::Experts as u32, index: 7, offset, bytes: 0, crc32c: 0, flags: 0, blake3: [0; 32] });
        u.seal()
    };
    for offset in [last.offset, last.offset + (6 << 20)] {
        verify(&write(dir.path(), &empty(offset)), None).unwrap_or_else(|e| panic!("at an end of the other: {e}"));
    }
    assert_eq!(refused(dir.path(), &empty(last.offset + (2 << 20))), format!("section {n} (EXPERTS) overlaps section {experts} (EXPERTS)"));
}

// ---------------------------------------------------------------- what the header and the tables promise

/// The checks of a tensor's place and stride are against the header's own constants. A file that promised one
/// byte passed with a tensor on any, and the first kernel that loaded a whole tile line from it faulted.
#[test]
fn a_file_that_promises_less_alignment_than_this_version_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = std::fs::read(tiny(dir.path())).unwrap();
    let promise = |mut b: Vec<u8>, at: usize, value: u32| {
        b[at..at + 4].copy_from_slice(&value.to_le_bytes());
        reseal(&mut b);
        b
    };
    let fields = [("align_tile", 112, 128), ("align_tensor", 116, 4096), ("align_section", 120, 2 << 20)];
    for (name, at, least) in fields {
        for value in [0, 1, least / 2, least - 1, least + 1, least + least / 2, u32::MAX] {
            assert_eq!(refused(dir.path(), &promise(good.clone(), at, value)), format!("{name} is {value}, not a power of two from {least} up"));
        }
    }
    // More than that is a writer's to promise, and to keep.
    let mut b = ImageBuilder::new(ArchId::TINY_FIXTURE, RecipeId::MXFP4);
    let s = b.section(SectionKind::Trunk, 0, 0).unwrap();
    b.tensor(s, desc("blk.0.mixer_norm", TensorRole::ResidMixerNorm as u16, 0, TensorFormat::RawBf16 as u16, &[4096], 8192), vec![0; 8192]).unwrap();
    let image = b.build().unwrap();
    for (at, kept, broken) in [(116, 8192, 1 << 20), (120, 2 << 20, 4 << 20)] {
        MemStore::from_bytes(&promise(image.clone(), at, kept)).unwrap();
        assert!(MemStore::from_bytes(&promise(image.clone(), at, broken)).is_err(), "{broken} at {at}");
    }
}

/// A file with holes is as long as it says and takes no room. Its index was read into memory, all of it, before
/// the digest could say that nobody wrote it.
#[test]
fn an_index_longer_than_any_is_refused_before_it_is_read() {
    let parse = |payload_offset: u64| {
        let header = FileHeader {
            version_major: 1,
            file_bytes: payload_offset + 4096,
            payload_offset,
            footer_offset: payload_offset,
            align_tile: 128,
            align_tensor: 4096,
            align_section: 2 << 20,
            checksum_kind: 3,
            ..Default::default()
        };
        let h = header.encode();
        let crc = u32::from_le_bytes(h[252..].try_into().unwrap());
        let f = FileFooter { file_bytes: header.file_bytes, header_crc32c: crc, payload_blake3: [0; 32] }.encode();
        Artifact::parse(header.file_bytes, &mut |off, n| match off {
            0 => Ok(h.to_vec()),
            4096 => Err(FormatError::Io(format!("would read {n} bytes"))),
            _ => Ok(f.to_vec()),
        })
        .map(|_| ())
    };
    let longest = 1 << 30;
    assert_eq!(parse(longest), Err(FormatError::Io(format!("would read {} bytes", longest - 4096))));
    for payload in [longest + (2 << 20), 1 << 40, 1 << 62] {
        let says = format!("an index region of {} bytes, and at most {longest} are read", payload - 4096);
        assert_eq!(parse(payload), Err(FormatError::Invalid(says)));
    }
}

/// A name is a tensor's stable identifier (§3.3), and whoever looks one up takes the first. The roles of the two
/// may differ, or be of a later version, of which one layer may have several.
#[test]
fn two_tensors_with_one_name_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let (a, b) = (2, good.tensors.len() - 1);
    for role in [None, Some(0x0099)] {
        let mut u = good.clone();
        u.tensors[b].name = u.tensors[a].name.clone();
        if let Some(role) = role {
            (u.tensors[a].role, u.tensors[b].role) = (role, role);
            (u.tensors[a].layer, u.tensors[b].layer) = (0, 0);
        }
        assert_eq!(refused(dir.path(), &u.seal()), format!("tensors {a} and {b} have one name, {}", good.tensors[a].name));
    }
}

/// Each name has its own place in the string table. Where descriptors may share one, each of them takes 128 bytes
/// of the file and up to 64 KB of memory. Here every name is the end of the first, and no two are equal.
#[test]
fn names_that_share_their_bytes_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut b = std::fs::read(tiny(dir.path())).unwrap();
    let h = FileHeader::decode(&b).unwrap();
    let (table, strings, last) = (h.tensor_table_offset as usize, h.string_table_offset as usize, h.string_table_bytes as usize - 1);
    b[strings..strings + last].fill(b'a');
    b[strings + last] = 0;
    for i in 0..h.tensor_count as usize {
        b[table + 128 * i..][..4].copy_from_slice(&(i as u32).to_le_bytes());
        b[table + 128 * i + 4..][..2].copy_from_slice(&((last - i) as u16).to_le_bytes());
    }
    reseal(&mut b);
    assert_eq!(refused(dir.path(), &b), "the names of the tensors are longer than the string table");
}

/// The end of the footer is zero (§3.4), and neither a checksum nor the check of the padding covered it.
#[test]
fn a_footer_with_more_in_it_than_this_version_knows_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = std::fs::read(tiny(dir.path())).unwrap();
    let footer = FileHeader::decode(&good).unwrap().footer_offset as usize;
    for at in [56, 63] {
        let mut b = good.clone();
        b[footer + at] = 1;
        assert_eq!(refused(dir.path(), &b), "non-zero reserved footer bytes");
    }
}

// ---------------------------------------------------------------- a load that fails

/// What the loader asks of a device, and a device can refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Call {
    Alloc,
    HostPtr,
    Adopt,
    Write,
    StreamCopy,
    StreamRead,
    Crc32c,
}

/// A device on the reference backend's memory. It keeps the books: what was taken and is not back yet, and
/// how often each call came. One call of its choice fails.
struct Device {
    inner: ReferenceBackend,
    info: SpkDeviceInfo,
    /// The call that fails, and which of its kind, from 0.
    fails: Option<(Call, usize)>,
    calls: std::cell::RefCell<HashMap<Call, usize>>,
    /// Every copy comes out with a bit flipped.
    damages: bool,
    /// Adopted memory gets another address than the host's.
    relocates: bool,
    /// Nothing can be handed back that was adopted.
    keeps: bool,
    /// A call failed, and nobody has waited for the device since.
    unreported: bool,
    buffers: Vec<Buf>,
    regions: Vec<HostRegion>,
}

impl Device {
    /// One that reads the host's page tables, or one that a load has to write everything to.
    fn new(pageable: bool) -> Device {
        let p = pageable as u32;
        // SAFETY: a record of integers and bytes, for which zero is a value.
        let zero: SpkDeviceInfo = unsafe { std::mem::zeroed() };
        Device {
            inner: ReferenceBackend::new(),
            info: SpkDeviceInfo { host_register_supported: 1, pageable_memory_access: p, pageable_uses_host_page_tables: p, ..zero },
            fails: None,
            calls: Default::default(),
            damages: false,
            relocates: false,
            keeps: false,
            unreported: false,
            buffers: vec![],
            regions: vec![],
        }
    }

    /// Whether this call is the one that fails.
    fn refuses(&self, call: Call) -> bool {
        let mut calls = self.calls.borrow_mut();
        let n = calls.entry(call).or_default();
        *n += 1;
        self.fails == Some((call, *n - 1))
    }

    fn enter(&mut self, call: Call) -> Result<(), BackendError> {
        if self.refuses(call) {
            self.unreported = true;
            return Err(BackendError::Device(format!("{call:?} was refused")));
        }
        Ok(())
    }

    fn holds_nothing(&self) -> bool {
        self.buffers.is_empty() && self.regions.is_empty() && self.inner.mem().allocated_bytes() == 0
    }
}

impl Backend for Device {
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        Some(self.info)
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        if self.refuses(Call::Alloc) {
            return Err(BackendError::OutOfMemory(bytes));
        }
        let buf = self.inner.alloc(bytes, class)?;
        self.buffers.push(buf);
        Ok(buf)
    }
    /// As `spk_rt_free` does it: it waits for the device first, and if the wait ends with the failure of
    /// earlier work, that is all it does.
    fn free(&mut self, buf: Buf) {
        let i = self.buffers.iter().position(|b| *b == buf).expect("a buffer of this device, freed for the first time");
        if !std::mem::take(&mut self.unreported) {
            self.inner.free(self.buffers.remove(i));
        }
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        match std::mem::take(&mut self.unreported) {
            true => Err(BackendError::Device("earlier work failed".into())),
            false => Ok(()),
        }
    }
    fn host_ptr(&self, dev: Dev, _bytes: u64) -> Option<*mut u8> {
        (!self.refuses(Call::HostPtr)).then_some(dev as *mut u8)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.enter(Call::Adopt)?;
        self.regions.push(region);
        Ok(self.inner.adopt(region, read_only)? + if self.relocates { 1 << 40 } else { 0 })
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        if self.keeps {
            return Err(BackendError::Device("cudaHostUnregister".into()));
        }
        let i = self.regions.iter().position(|r| *r == region).expect("a region of this device, released for the first time");
        self.regions.remove(i);
        self.inner.release(region)
    }
    fn stream_read(&mut self, _dev: Dev, _bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.enter(Call::StreamRead)?;
        Ok(Some(StreamRead { seconds: 0.0, checksum: 0 }))
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.enter(Call::StreamCopy)?;
        // SAFETY: the loader passes a range of its own mapping.
        let mut data = unsafe { std::slice::from_raw_parts(src as *const u8, bytes as usize) }.to_vec();
        data[0] ^= self.damages as u8;
        self.inner.write(dst, &data)?;
        Ok(Some(StreamRead { seconds: 0.0, checksum: 0 }))
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.enter(Call::Crc32c)?;
        let mut data = vec![0u8; bytes as usize];
        self.inner.read(dev, &mut data)?;
        Ok(Some(crc32c(&data)))
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.enter(Call::Write)?;
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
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
}

fn tier(residency: ResidencyPolicy) -> OpenOptions {
    OpenOptions { residency, ..OpenOptions::default() }
}

/// Each tier on each kind of device it runs on. A load that comes through shows which calls it makes, and is
/// then repeated with each of them failing in turn: whichever it is, the caller gets the reason, and the
/// device gets back everything it gave.
#[test]
fn a_load_that_fails_at_any_step_gives_back_all_it_took() {
    use Call::*;
    use ResidencyPolicy as R;
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let tiers: [(R, bool, Residency, &[Call]); 7] = [
        // The copy kernel takes whole 16-byte words, and `write` the rest of a section.
        (R::Device, true, Residency::Device, &[Alloc, StreamCopy, Write, Crc32c]),
        (R::Device, false, Residency::Device, &[Alloc, Write, Crc32c]),
        (R::Pinned, true, Residency::Pinned, &[Alloc, HostPtr]),
        (R::Hybrid, true, Residency::Hybrid, &[Alloc, StreamRead, StreamCopy, Write, Crc32c]),
        (R::Registered, true, Residency::Registered, &[Adopt, StreamRead]),
        (R::Registered, false, Residency::Registered, &[Adopt, StreamRead]),
        (R::Pageable, true, Residency::Pageable, &[StreamRead]),
    ];
    for (policy, pageable, residency, asks) in tiers {
        let mut device = Device::new(pageable);
        let (mut store, _) = MmapStore::open_on(&path, tier(policy), &mut device).unwrap_or_else(|e| panic!("{policy:?}: {e}"));
        assert_eq!(store.residency(), residency);
        let calls = device.calls.borrow().clone();
        assert_eq!(calls.keys().copied().collect::<HashSet<_>>(), asks.iter().copied().collect(), "{policy:?}: what a load asks for");
        assert_eq!(device.holds_nothing(), policy == R::Pageable, "{policy:?}: the store has it");
        store.unload(&mut device).unwrap();
        assert!(device.holds_nothing(), "{policy:?}: and gives it back");
        assert_eq!(store.residency(), Residency::HostOnly);

        for (call, n) in calls.into_iter().flat_map(|(call, n)| (0..n).map(move |i| (call, i))) {
            let what = format!("{policy:?}, pageable {pageable}, {call:?} {n}");
            let mut device = Device::new(pageable);
            device.fails = Some((call, n));
            let e = MmapStore::open_on(&path, tier(policy), &mut device).map(|_| ()).expect_err(&what);
            assert!(device.holds_nothing(), "{what}: {} buffers and {} regions are lost", device.buffers.len(), device.regions.len());
            match call {
                Alloc => assert!(matches!(&e, FormatError::OutOfMemory(m) if m.contains("OutOfMemory")), "{what}: {e}"),
                HostPtr => assert!(matches!(&e, FormatError::Unsupported(m) if m.contains("not host-visible")), "{what}: {e}"),
                _ => assert!(matches!(&e, FormatError::Device(m) if m.contains(&format!("{call:?} was refused"))), "{what}: {e}"),
            }
        }
    }
}

/// The failures that are no call's: a device that damages what it is given, one that has the host's memory
/// elsewhere, a file that has become shorter, and memory that may not be locked.
#[test]
fn a_load_that_fails_for_another_reason_gives_back_all_it_took() {
    use ResidencyPolicy as R;
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let fails = |policy, pageable, change: &dyn Fn(&mut Device), opts: OpenOptions| {
        let mut device = Device::new(pageable);
        change(&mut device);
        let e = MmapStore::open_on(&path, OpenOptions { residency: policy, ..opts }, &mut device).map(|_| ()).expect_err("it has a reason to fail");
        assert!(device.holds_nothing() || device.keeps, "{policy:?}: {} buffers and {} regions are lost", device.buffers.len(), device.regions.len());
        e
    };
    for policy in [R::Device, R::Hybrid] {
        let e = fails(policy, true, &|d| d.damages = true, OpenOptions::default());
        assert!(matches!(&e, FormatError::Checksum(m) if m.contains("damaged copy")), "{e}");
    }
    let e = fails(R::Registered, true, &|d| d.relocates = true, OpenOptions::default());
    assert!(matches!(&e, FormatError::Unsupported(m) if m.contains("differs from its host address")), "{e}");
    // The reason that the load failed, not the one that its clean-up did.
    let e = fails(R::Registered, true, &|d| (d.keeps, d.fails) = (true, Some((Call::StreamRead, 1))), OpenOptions::default());
    assert!(matches!(&e, FormatError::Device(m) if m.contains("StreamRead was refused")), "{e}");

    // The file loses its end between the two halves of a load. The kernel says so where it is told to
    // populate; one that does not know how (before Linux 5.14) would be asked to read the pages instead.
    let store = MmapStore::open(&path, R::Auto).unwrap();
    // SAFETY: a page of a live mapping of a whole file; the advice changes none of its bytes.
    let populates = unsafe { libc::madvise(store.bytes().as_ptr() as *mut libc::c_void, 4096, 22) } == 0;
    drop(store);
    for (policy, says) in [(R::Pinned, "reading the artifact into pinned memory"), (R::Device, "MADV_POPULATE_READ")] {
        if policy == R::Device && !populates {
            continue;
        }
        let short = write(dir.path(), &std::fs::read(&path).unwrap());
        let (store, report) = MmapStore::prepare(&short, &tier(policy)).unwrap();
        std::fs::OpenOptions::new().write(true).open(&short).unwrap().set_len(store.artifact().header.payload_offset + 4096).unwrap();
        let mut device = Device::new(true);
        let e = store.place_on(tier(policy), &mut device, report).map(|_| ()).expect_err("most of the file is gone");
        assert!(matches!(&e, FormatError::Io(m) if m.contains(says)), "{e}");
        assert_eq!(device.calls.borrow()[&Call::Alloc], 5, "{policy:?}: it had taken memory for all sections");
        assert!(device.holds_nothing(), "{policy:?}: {} buffers are lost", device.buffers.len());
    }
}

/// `--mlock on` fails the load where the limit is too low. A process that may lock what it likes has no
/// limit, and then the load comes through.
#[test]
fn a_load_that_may_not_lock_its_memory_gives_back_all_it_took() {
    use ResidencyPolicy as R;
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: `limit` is a valid record for both calls. No other test here asks for locked memory.
    assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) }, 0);
    let none = libc::rlimit { rlim_cur: 0, ..limit };
    // SAFETY: as above.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &none) }, 0);
    for policy in [R::Hybrid, R::Registered] {
        let mut device = Device::new(true);
        match MmapStore::open_on(&path, OpenOptions { mlock: MlockPolicy::On, ..tier(policy) }, &mut device) {
            Ok((mut store, _)) => store.unload(&mut device).unwrap(),
            Err(e) => assert!(matches!(&e, FormatError::Io(m) if m.contains("RLIMIT_MEMLOCK")), "{e}"),
        }
        assert!(device.holds_nothing(), "{policy:?}: {} buffers and {} regions are lost", device.buffers.len(), device.regions.len());
    }
    // SAFETY: as above.
    unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) };
}

/// A device that has no memory left, or that fails, is not a file that cannot be read: each has a kind of its own,
/// by which a command ends as it does for a device, and a text that says whose failure it is. Both were `Io`, and
/// the first said `I/O error: OutOfMemory(4096)`.
#[test]
fn a_device_that_fails_is_not_taken_for_a_file_that_cannot_be_read() {
    use ResidencyPolicy as R;
    let dir = tempfile::tempdir().unwrap();
    let path = tiny(dir.path());
    let fails = |policy, call, n| {
        let mut device = Device::new(true);
        device.fails = Some((call, n));
        MmapStore::open_on(&path, tier(policy), &mut device).map(|_| ()).expect_err("the device refuses")
    };
    for policy in [R::Device, R::Pinned, R::Hybrid] {
        let e = fails(policy, Call::Alloc, 0);
        assert!(matches!(&e, FormatError::OutOfMemory(m) if m.contains("OutOfMemory(")), "{policy:?}: {e:?}");
        assert!(e.to_string().starts_with("the device is out of memory, the file is not at fault: "), "{policy:?}: {e}");
    }
    for (policy, call) in [(R::Device, Call::StreamCopy), (R::Device, Call::Crc32c), (R::Registered, Call::Adopt), (R::Pageable, Call::StreamRead)] {
        let e = fails(policy, call, 0);
        assert!(matches!(&e, FormatError::Device(m) if m.contains(&format!("{call:?} was refused"))), "{policy:?}: {e:?}");
        assert!(e.to_string().starts_with("the device failed, the file is not at fault: "), "{policy:?}: {e}");
    }
    // Memory that a device does not hand back: the same when the store is taken off it.
    let mut device = Device::new(true);
    let (mut store, _) = MmapStore::open_on(&path, tier(R::Registered), &mut device).unwrap();
    device.keeps = true;
    let e = store.unload(&mut device).unwrap_err();
    assert!(matches!(&e, FormatError::Device(m) if m.contains("cudaHostUnregister")), "{e:?}");
    // What the device cannot do at all keeps its own kind, and a file that is not there its own text.
    let mut device = Device::new(true);
    device.fails = Some((Call::HostPtr, 0));
    let e = MmapStore::open_on(&path, tier(R::Pinned), &mut device).map(|_| ()).unwrap_err();
    assert!(matches!(&e, FormatError::Unsupported(m) if !m.contains("at fault")), "{e}");
    let e = MmapStore::open_on(&dir.path().join("none.splug"), tier(R::Device), &mut Device::new(true)).map(|_| ()).unwrap_err();
    assert!(matches!(&e, FormatError::Io(m) if !m.contains("device")), "{e}");
}

/// A device tier makes resident what a kernel reads. A section of an unknown kind is none of it.
#[test]
fn a_section_of_an_unknown_kind_is_not_copied_to_a_device() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let at = end(&find(&good, SectionKind::Trunk)) + 1;
    let path = write(dir.path(), &with_section(good, LATER, at, &[9; 100]).seal());
    for policy in [ResidencyPolicy::Device, ResidencyPolicy::Pinned, ResidencyPolicy::Hybrid, ResidencyPolicy::Registered, ResidencyPolicy::Pageable] {
        let mut device = Device::new(true);
        let (mut store, _) = MmapStore::open_on(&path, tier(policy), &mut device).unwrap();
        let of = |call| device.calls.borrow().get(&call).copied().unwrap_or(0);
        assert_eq!(of(Call::Alloc) + of(Call::StreamRead), 5, "{policy:?}: the five sections of this version");
        store.unload(&mut device).unwrap();
        assert!(device.holds_nothing());
    }
}

// ---------------------------------------------------------------- ids

/// The table of the Muse fixture's `tokenizer.json`, whose special tokens have ids of their own, with
/// another id for the last of them.
fn table_with_id(id: u32) -> TokTab {
    let mut t = tokenizer_json::read(muse::TOKENIZER_JSON.as_bytes()).unwrap();
    assert_eq!(t.layout, IdLayout::RegularFirst);
    t.specials.last_mut().unwrap().id = id;
    t
}

/// `vocab_size` is one more than the highest id, and as wide as an id. So the highest id that a u32 holds
/// is no token's: with it, the size left out the special tokens in a release build, and panicked in others.
#[test]
fn the_highest_id_of_all_is_no_tokens() {
    let id = u32::MAX;
    let t = table_with_id(id);
    assert_eq!(t.vocab_size(), u32::MAX, "as near as it can get, and no panic");
    match TokTab::decode(&t.encode()) {
        Err(FormatError::Invalid(m)) => assert!(m.contains("META_TOKTAB") && m.contains("special token ids out of place"), "{m}"),
        other => panic!("{other:?}"),
    }
    // A table by hand is not a table that was read.
    let by_hand = TokTab {
        layout: IdLayout::RegularFirst,
        offsets: vec![0],
        bytes: vec![],
        specials: vec![Special { id, is_control: true, is_text: false, text: "<|last|>".into() }],
        pattern: "x".into(),
    };
    assert_eq!(by_hand.vocab_size(), u32::MAX);
    assert!(TokTab::decode(&by_hand.encode()).is_err());

    // One less is an id like any other, and the size is right.
    let t = table_with_id(id - 1);
    assert_eq!(t.vocab_size(), u32::MAX);
    assert_eq!(TokTab::decode(&t.encode()).unwrap(), t);
    assert_eq!(table_with_id(600).vocab_size(), 601);
}

/// The converter's side of it: the file that the table is made from.
#[test]
fn a_tokenizer_json_with_the_highest_id_of_all_is_refused_by_name() {
    let with_id = |id: u32| {
        let mut v: Value = serde_json::from_str(muse::TOKENIZER_JSON).unwrap();
        let added = v["added_tokens"].as_array_mut().unwrap().last_mut().unwrap();
        added["id"] = json!(id);
        let name = added["content"].as_str().unwrap().to_string();
        (name, TokTab::from_json(v.to_string().as_bytes()))
    };
    let (name, read) = with_id(u32::MAX);
    match read {
        Err(FormatError::Inventory(m)) => assert!(m.contains("tokenizer.json") && m.contains(&name) && m.contains("4294967295"), "{m}"),
        other => panic!("{other:?}"),
    }
    let (_, read) = with_id(u32::MAX - 1);
    let t = read.unwrap();
    assert_eq!((t.specials.last().unwrap().id, t.vocab_size()), (u32::MAX - 1, u32::MAX));
    assert_eq!(TokTab::decode(&t.encode()).unwrap(), t);
}

/// In an artifact: a server gets no tokenizer from it, instead of one whose vocabulary ends before its
/// special tokens.
#[test]
fn an_artifact_whose_tokenizer_has_the_highest_id_of_all_has_no_tokenizer() {
    let dir = tempfile::tempdir().unwrap();
    let mut u = Unsealed::read(&tiny(dir.path())).unwrap();
    let table = table_with_id(u32::MAX).encode();
    let i = u.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaTokTab)).unwrap();
    let old = u.sections[i].clone();
    u.bytes[old.offset as usize..end(&old) as usize].fill(0);
    let free = index_end(&u).next_multiple_of(4096);
    u.bytes[free as usize..][..table.len()].copy_from_slice(&table);
    (u.sections[i].offset, u.sections[i].bytes) = (free, table.len() as u64);
    let p = write(dir.path(), &u.seal());
    let store = MmapStore::open(&p, ResidencyPolicy::Auto).unwrap();
    assert!(matches!(Tekken::from_store(&store), Err(FormatError::Invalid(m)) if m.contains("META_TOKTAB")));
    assert!(matches!(verify(&p, None), Err(FormatError::Invalid(m)) if m.contains("META_TOKTAB")));
}

/// The offsets of the table's parts, any of which may be near the end of the address space.
#[test]
fn a_token_table_with_offsets_that_overflow_is_refused() {
    let good = tokenizer_json::read(muse::TOKENIZER_JSON.as_bytes()).unwrap().encode();
    TokTab::decode(&good).unwrap();
    for field in [24, 32, 40, 48] {
        for value in [0, 1, 1 << 32, 1 << 63, u64::MAX - 64, u64::MAX] {
            let mut b = good.clone();
            b[field..field + 8].copy_from_slice(&u64::to_le_bytes(value));
            let e = TokTab::decode(&b).unwrap_err();
            assert_eq!(e, FormatError::Invalid("META_TOKTAB: inconsistent offsets".into()), "field {field}: {value}");
        }
    }
    // Counts that no table of this size has: the checksum covers what comes after them.
    for field in [12, 16, 56] {
        let mut b = good.clone();
        b[field..field + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(TokTab::decode(&b).unwrap_err(), FormatError::Invalid("META_TOKTAB: inconsistent offsets".into()), "field {field}");
    }
}

// ---------------------------------------------------------------- dimensions

/// The parameters of each family, small enough to plan a thousand times: name, recipe, rows of the draft head.
fn families() -> Vec<(&'static str, Value, RecipeId, Option<u64>)> {
    let tiny: Value = serde_json::from_str(&fixture::params_json()).unwrap();
    let dense = json!({
        "sparkplug_arch": "tiny_dense", "dim": 64, "n_layers": 2, "head_dim": 16, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2,
        "norm_eps": 1e-5, "vocab_size": 512, "rope_theta": 10000.0, "max_position_embeddings": 4096
    });
    vec![
        ("hybrid", tiny.clone(), RecipeId::MXFP4, Some(256)),
        ("hybrid with W25 experts", tiny, RecipeId::W25_INT4_MXFP8, Some(256)),
        ("dense", dense, RecipeId::INT4, None),
        ("muse", wide::muse(), RecipeId::INT4, None),
        ("muse with a drafter", wide::muse_with_drafter(), RecipeId::PACKED_INT4, None),
        ("qwen4", wide::qwen4(), RecipeId::FP8, Some(256)),
        ("qwen4 in INT4", wide::qwen4(), RecipeId::INT4_FP8, Some(256)),
    ]
}

/// The tensors that a file of parameters calls for.
fn plan(params: &Value, recipe: RecipeId, shortlist: Option<u64>) -> Result<Vec<Planned>, FormatError> {
    tensors(&Dims::from_params(params.to_string().as_bytes())?, recipe, shortlist, None)
}

/// `params` with other values at these JSON pointers.
fn with(params: &Value, edits: &[(&str, u64)]) -> Value {
    let mut v = params.clone();
    for (at, value) in edits {
        *v.pointer_mut(at).unwrap_or_else(|| panic!("no {at}")) = json!(value);
    }
    v
}

/// A product that wraps around can come out right: 2⁵⁹ + 2 heads of 32 made as many rows as the fixture's 2
/// do, and a release build took them for the same model. A debug build panicked.
#[test]
fn heads_times_head_dim_that_overflows_is_an_error() {
    // Each of these comes out as the right number in 64 bits.
    let cases: [(usize, &str, u64, &str); 9] = [
        (0, "/n_heads", (1 << 59) + 2, "n_heads × head_dim"),
        (0, "/n_kv_heads", (1 << 59) + 1, "n_kv_heads × head_dim"),
        (0, "/head_dim", (1 << 63) + 32, "n_heads × head_dim"),
        (0, "/gdp/n_qk_heads", (1 << 61) + 4, "gdp"),
        (0, "/gdp/num_householder", (1 << 59) + 3, "gdp"),
        (0, "/dsa/n_heads", (1 << 60) + 2, "dsa.n_heads × dsa.head_dim"),
        (2, "/n_heads", (1 << 60) + 4, "n_heads × head_dim"),
        (2, "/head_dim", (1 << 62) + 16, "n_heads × head_dim"),
        (4, "/drafter/conv_taps", (1 << 57) + 2, "conv"),
    ];
    let families = families();
    for (family, at, value, names) in cases {
        let (which, params, recipe, shortlist) = &families[family];
        plan(params, *recipe, *shortlist).unwrap_or_else(|e| panic!("{which}: {e}"));
        match plan(&with(params, &[(at, value)]), *recipe, *shortlist) {
            Err(FormatError::Inventory(m)) => assert!(m.contains(names) && m.contains("overflows"), "{which}, {at}: {m}"),
            other => panic!("{which}, {at} = {value}: {:?}", other.map(|p| p.len())),
        }
    }
    // The heads fail where the parameters are read, before there is a list.
    let params = with(&families[0].1, &[("/n_heads", (1 << 59) + 2)]);
    assert!(matches!(Dims::from_params(params.to_string().as_bytes()), Err(FormatError::Inventory(_))));
}

/// The tensor table has 32 bits for each side of a tensor. A side that needs more lost the rest of them.
#[test]
fn a_dimension_that_the_tensor_table_cannot_hold_is_an_error() {
    for (which, params, recipe, shortlist) in families() {
        let sides: &[&str] = match which {
            "dense" | "muse" => &["/dim", "/hidden_dim", "/vocab_size"],
            "muse with a drafter" => &["/hidden_dim", "/vocab_size", "/drafter/hidden_dim", "/drafter/selector/rank"],
            "qwen4" | "qwen4 in INT4" => {
                &["/dim", "/vocab_size", "/residual/rank", "/delta_net/conv", "/ngram/embed_dim", "/ngram/table_rows", "/moe/experts", "/moe/hidden"]
            }
            _ => &["/dim", "/hidden_dim", "/vocab_size", "/dsa/head_dim", "/moe/num_experts", "/moe/expert_hidden_dim", "/moe/expert_latent_dim"],
        };
        for at in sides {
            let value = params.pointer(at).unwrap().as_u64().unwrap();
            match plan(&with(&params, &[(at, (1 << 32) + value)]), recipe, shortlist) {
                Err(FormatError::Inventory(m)) => assert!(m.contains("more than the tensor table holds"), "{which}, {at}: {m}"),
                other => panic!("{which}, {at}: {:?}", other.map(|p| p.len())),
            }
        }
    }
}

/// Each side fits into the tensor table, and what they make fits into no file. The embeddings of the first
/// have 2⁶⁴ bytes and 137 GB, of which 64 bits keep the 137 GB. Those of the second would just fit, alone.
#[test]
fn a_model_larger_than_any_file_is_an_error() {
    let (_, params, recipe, shortlist) = &families()[2];
    for (dim, vocab) in [((1 << 32) - 64, (1 << 31) + 48), (1 << 31, (1 << 31) - (1 << 20))] {
        match plan(&with(params, &[("/dim", dim), ("/vocab_size", vocab)]), *recipe, *shortlist) {
            Err(FormatError::Inventory(m)) => assert!(m.contains("embed.tok") && m.contains("larger than any file"), "{m}"),
            other => panic!("{dim} × {vocab}: {:?}", other.map(|p| p.len())),
        }
    }
}

/// Qwen4 MoE's list has its own module, and gives the sides of some tensors to the builder here without a
/// look and without a way to hear of an error. The list as a whole is refused then.
#[test]
fn a_list_of_another_module_is_refused_when_a_tensor_of_it_overflows() {
    let params = wide::qwen4();
    for recipe in [RecipeId::FP8, RecipeId::NVFP4, RecipeId::INT4_FP8] {
        plan(&params, recipe, Some(256)).unwrap();
        // A side that loses its upper half, and sizes that 64 bits do not hold.
        let large = [(1 << 32) + 256, 1 << 50, 1 << 62, 1 << 63, u64::MAX];
        let sides = ["/vocab_size", "/residual/rank", "/delta_net/conv", "/ngram/conv", "/moe/shared_hidden", "/moe/experts"];
        for (at, value) in sides.iter().flat_map(|at| large.map(|value| (at, value))) {
            match plan(&with(&params, &[(at, value)]), recipe, Some(256)) {
                Err(FormatError::Inventory(_)) => {}
                other => panic!("{}, {at} = {value}: {:?}", recipe.name(), other.map(|p| p.len())),
            }
        }
    }
}

/// The numbers in `v`, by JSON pointer. Of a list, which has as many entries as there are layers, none.
fn numbers(v: &Value, at: &str, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| numbers(v, &format!("{at}/{k}"), out)),
        Value::Number(n) if n.is_u64() => out.push(at.to_string()),
        _ => {}
    }
}

/// Any two numbers of the parameters, as large as they get or 0: there is an error, or a list without an empty
/// tensor whose sizes are those of its shapes and fit into a file. These tests run with overflow checks, so that a product that
/// nobody looks at panics here.
#[test]
fn no_dimensions_make_a_plan_that_overflows() {
    const EXTREME: [u64; 10] = [u64::MAX, u64::MAX - 1, 1 << 63, (1 << 62) + 64, 1 << 48, 1 << 32, (1 << 32) - 512, 1 << 31, 1 << 16, 0];
    for (which, params, recipe, shortlist) in families() {
        let mut names = vec![];
        numbers(&params, "", &mut names);
        // The layers are counted, not multiplied, and are as many as the lists that go with them have entries.
        names.retain(|n| !n.ends_with("/n_layers"));
        assert!(names.len() > 6, "{names:?}");
        let (mut refused, mut planned) = (0, 0);
        for (i, a) in names.iter().enumerate() {
            for (b, x, y) in names[i..].iter().flat_map(|b| EXTREME.iter().flat_map(move |&x| EXTREME.iter().map(move |&y| (b, x, y)))) {
                match plan(&with(&params, &[(a, x), (b, y)]), recipe, shortlist) {
                    Err(FormatError::Inventory(_) | FormatError::Unsupported(_)) => refused += 1,
                    Err(e) => panic!("{which}, {a} = {x}, {b} = {y}: {e}"),
                    Ok(list) => {
                        planned += 1;
                        let total: u128 = list.iter().map(|t| t.bytes as u128).sum();
                        assert!(total <= i64::MAX as u128, "{which}, {a} = {x}, {b} = {y}: {total} bytes");
                        for t in &list {
                            // No format has less than a quarter of a byte for an element, nor more than eight.
                            let elements: u128 = t.shape.iter().map(|&n| n as u128).product();
                            assert!(
                                elements > 0 && (elements / 4..=8 * elements + 65536 * t.shape[0] as u128).contains(&(t.bytes as u128)),
                                "{which}, {a} = {x}, {b} = {y}: {t:?}"
                            );
                        }
                    }
                }
            }
        }
        assert!(refused > 100 && planned > 0, "{which}: {refused} refused, {planned} planned");
    }
}

/// The same through a file: the artifact's own parameters are the reader's input like the rest of it.
#[test]
fn an_artifact_whose_parameters_overflow_is_refused_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let good = Unsealed::read(&tiny(dir.path())).unwrap();
    let i = good.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaParams)).unwrap();
    let old = &good.sections[i];
    let params: Value = serde_json::from_slice(&good.bytes[old.offset as usize..end(old) as usize]).unwrap();
    // The same number of rows, in 64 bits.
    for (at, value) in [("/n_heads", (1u64 << 59) + 2), ("/n_kv_heads", (1 << 59) + 1), ("/gdp/num_householder", (1 << 59) + 3)] {
        let blob = serde_json::to_vec_pretty(&with(&params, &[(at, value)])).unwrap();
        let mut u = good.clone();
        assert!(old.offset + blob.len() as u64 <= good.sections[i + 1].offset, "there is room on its last page");
        u.bytes[old.offset as usize..][..blob.len()].copy_from_slice(&blob);
        u.sections[i].bytes = blob.len() as u64;
        let p = write(dir.path(), &u.seal());
        let e = MmapStore::open(&p, ResidencyPolicy::Auto).map(|_| ()).unwrap_err();
        assert!(matches!(&e, FormatError::Invalid(m) if m.contains("overflows")), "{at}: {e}");
        assert_eq!(verify(&p, None).map(|_| ()), Err(e));
    }
}

/// A norm that adds nothing under its root, and a context of no token: no converter writes such parameters, and in
/// an artifact nobody looked at them before a runtime did, so that `verify` and the serving path called a file
/// whole that no program serves. The parameters of a dense and of a Qwen4 MoE model are the canonical ones.
#[test]
fn an_artifact_whose_parameters_describe_no_model_is_refused_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let dense = fixture::dense::build_artifact(dir.path(), 7, fixture::dense::Variant::NATIVE).unwrap().1.output;
    let qwen4 = fixture::qwen4::build_artifact(dir.path(), 7, RecipeId::FP8).unwrap().1.output;
    // What FP32 takes for 0 or for infinite is as little a number to add or to divide by.
    let no_factor = [json!(0), json!(0.0), json!(-1e-6), json!(1e-60), json!(1e300)];
    let mut cases: Vec<(&Path, &str, Value, &str)> = vec![(&dense, "/max_position_embeddings", json!(0), "a context of 0 tokens")];
    for artifact in [&dense, &qwen4] {
        cases.extend(no_factor.iter().map(|x| (artifact.as_path(), "/norm_eps", x.clone(), "`norm_eps` is ")));
    }
    for (artifact, at, value, says) in cases {
        let good = Unsealed::read(artifact).unwrap();
        let i = good.sections.iter().position(|s| s.kind() == Some(SectionKind::MetaParams)).unwrap();
        let old = &good.sections[i];
        let mut params: Value = serde_json::from_slice(&good.bytes[old.offset as usize..end(old) as usize]).unwrap();
        *params.pointer_mut(at).unwrap_or_else(|| panic!("no {at}")) = value.clone();
        let blob = serde_json::to_vec_pretty(&params).unwrap();
        let mut u = good.clone();
        assert!(old.offset + blob.len() as u64 <= good.sections[i + 1].offset, "there is room on its last page");
        u.bytes[old.offset as usize..][..blob.len()].copy_from_slice(&blob);
        u.sections[i].bytes = blob.len() as u64;
        let p = write(dir.path(), &u.seal());
        let what = format!("{}, {at} {value}", artifact.display());
        let e = MmapStore::open(&p, ResidencyPolicy::Auto).map(|_| ()).expect_err(&what);
        assert!(matches!(&e, FormatError::Invalid(m) if m.contains("params.json: ") && m.contains(says)), "{what}: {e}");
        assert_eq!(verify(&p, None).map(|_| ()), Err(e), "{what}");
    }
    // The files as they were converted, and a dense one that leaves both numbers to their defaults.
    for artifact in [&dense, &qwen4] {
        MmapStore::open(artifact, ResidencyPolicy::Auto).unwrap();
        verify(artifact, None).unwrap();
    }
    let mut params = serde_json::from_str::<Value>(&fixture::dense::params_json(fixture::dense::Variant::NATIVE)).unwrap();
    let Some(file) = params.as_object_mut() else { unreachable!() };
    file.remove("norm_eps");
    file.remove("max_position_embeddings");
    let dims = Dims::from_params(params.to_string().as_bytes()).unwrap();
    assert_eq!(dims.dense.unwrap().norm_eps, 1e-5);
}

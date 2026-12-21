//! The prune pack as bytes (docs/V2_DEAD_NEURON_PRUNING.md §5).
//!
//! `raw` below is a second reader, written from the tables of the document and sharing no code
//! with the crate: fixed offsets, the plane arithmetic and the record sizes. A pack written by
//! the crate must mean the same thing to both readers — that is what makes the document a
//! specification and not a description. The rest of the file is what a reader must be able to
//! rely on: alignment, determinism, and that no damaged pack is ever accepted.
use std::io::Cursor;

use sparkplug_core::layouts as el;

use sparkplug_prune::bits::LiveMask;
use sparkplug_prune::error::PruneError;
use sparkplug_prune::eval::PrunedExpert;
use sparkplug_prune::fixture::{LayerFixture, Rng};
use sparkplug_prune::mask::{self, LayerSpec, PackOptions, PackView, PackWriter};
use sparkplug_prune::mmap::MappedPack;
use sparkplug_prune::payload::{FfnGeom, PayloadKind};
use sparkplug_prune::pipeline::{describe_pack, repack, repack_to, spec_for, MaskSource, RepackOptions};
use sparkplug_prune::plan::{Located, PrunePlan};
use sparkplug_prune::policy::Policy;
use sparkplug_prune::source::FixtureSource;

/// An independent reader of the documented layout.
mod raw {
    pub fn u32le(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    pub fn u64le(b: &[u8], o: usize) -> u64 {
        u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }

    pub fn up(x: usize, a: usize) -> usize {
        x.div_ceil(a) * a
    }

    pub const BF16: u32 = 1;
    pub const F32: u32 = 2;
    pub const INT4: u32 = 16;
    pub const W25: u32 = 18;
    pub const MXFP4: u32 = 19;
    pub const F16: u32 = 0x8001;

    /// §5.2: the 256-byte header.
    #[derive(Debug, Clone)]
    pub struct Header {
        pub file_bytes: u64,
        pub flags: u64,
        pub criterion: u32,
        pub layer_table_offset: u64,
        pub layer_count: u32,
        pub expert_table_offset: u64,
        pub expert_count: u32,
        pub planes_offset: u64,
        pub index_end: u64,
        pub records_offset: u64,
        pub records_end: u64,
        pub index_blake3: [u8; 32],
        pub records_blake3: [u8; 32],
        pub source_id: [u8; 16],
        pub total_units: u64,
        pub footer_offset: u64,
        pub live_units: u64,
        pub layer_table_crc: u32,
        pub expert_table_crc: u32,
        pub align_record: u32,
        pub header_crc: u32,
    }

    pub fn header(b: &[u8]) -> Header {
        assert_eq!(&b[0..8], b"SPPRMASK");
        assert_eq!((u32le(b, 8), u32le(b, 16), u32le(b, 20)), (1, 256, 0x0102_0304), "major version, header size, endian tag");
        assert_eq!((u32le(b, 60), u32le(b, 76)), (128, 32), "entry sizes");
        assert_eq!((u32le(b, 112), u32le(b, 116), u32le(b, 120), u32le(b, 124)), (128, 4096, 2 << 20, 3), "alignments, checksum kind");
        assert!(b[244..252].iter().all(|&x| x == 0), "reserved");
        Header {
            file_bytes: u64le(b, 24),
            flags: u64le(b, 32),
            criterion: u32le(b, 40),
            layer_table_offset: u64le(b, 48),
            layer_count: u32le(b, 56),
            expert_table_offset: u64le(b, 64),
            expert_count: u32le(b, 72),
            planes_offset: u64le(b, 80),
            index_end: u64le(b, 88),
            records_offset: u64le(b, 96),
            records_end: u64le(b, 104),
            index_blake3: b[128..160].try_into().unwrap(),
            records_blake3: b[160..192].try_into().unwrap(),
            source_id: b[192..208].try_into().unwrap(),
            total_units: u64le(b, 208),
            footer_offset: u64le(b, 216),
            live_units: u64le(b, 224),
            layer_table_crc: u32le(b, 232),
            expert_table_crc: u32le(b, 236),
            align_record: u32le(b, 240),
            header_crc: u32le(b, 252),
        }
    }

    /// §5.3: one 128-byte layer entry.
    #[derive(Debug, Clone, Copy)]
    pub struct Layer {
        pub layer_id: u32,
        pub kind: u32,
        pub n_experts: u32,
        pub hidden: usize,
        pub d_in: usize,
        pub d_out: usize,
        pub gated: bool,
        pub first_expert: u32,
        pub row_granule: u32,
        pub group_granule: usize,
        pub mask_stride: u64,
        pub ait_stride: u64,
        pub mask_offset: u64,
        pub ait_offset: u64,
        pub records_offset: u64,
        pub records_bytes: u64,
        pub dense_record_bytes: u64,
        pub live_units: u64,
        pub mask_crc: u32,
        pub ait_crc: u32,
        pub aux: u64,
        pub col_granule: usize,
    }

    pub fn layer(b: &[u8]) -> Layer {
        assert!(b[116..128].iter().all(|&x| x == 0), "reserved");
        Layer {
            layer_id: u32le(b, 0),
            kind: u32le(b, 4),
            n_experts: u32le(b, 8),
            hidden: u32le(b, 12) as usize,
            d_in: u32le(b, 16) as usize,
            d_out: u32le(b, 20) as usize,
            gated: u32le(b, 24) & 1 == 1,
            first_expert: u32le(b, 28),
            row_granule: u32le(b, 32),
            group_granule: u32le(b, 36) as usize,
            mask_stride: u32le(b, 40) as u64,
            ait_stride: u32le(b, 44) as u64,
            mask_offset: u64le(b, 48),
            ait_offset: u64le(b, 56),
            records_offset: u64le(b, 64),
            records_bytes: u64le(b, 72),
            dense_record_bytes: u64le(b, 80),
            live_units: u64le(b, 88),
            mask_crc: u32le(b, 96),
            ait_crc: u32le(b, 100),
            aux: u64le(b, 104),
            col_granule: u32le(b, 112) as usize,
        }
    }

    /// §5.4: one 32-byte expert entry.
    #[derive(Debug, Clone, Copy)]
    pub struct Expert {
        pub record_offset: u64,
        pub record_bytes: usize,
        pub n_live: usize,
        pub n_groups: usize,
        pub flags: u32,
        pub record_crc: u32,
        pub source_crc: u32,
    }

    pub fn expert(b: &[u8]) -> Expert {
        Expert {
            record_offset: u64le(b, 0),
            record_bytes: u32le(b, 8) as usize,
            n_live: u32le(b, 12) as usize,
            n_groups: u32le(b, 16) as usize,
            flags: u32le(b, 20),
            record_crc: u32le(b, 24),
            source_crc: u32le(b, 28),
        }
    }

    /// The planes of a record, as `(offset, bytes)`, in stored order.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct Planes {
        pub up_codes: (usize, usize),
        pub up_scales: (usize, usize),
        pub gate_codes: (usize, usize),
        pub down_codes: (usize, usize),
        pub down_scales: (usize, usize),
        pub n_cols: usize,
        pub bytes: usize,
    }

    /// §3: `(codes bytes, scales bytes)` of a stored `[rows, cols]` matrix with `groups` scale
    /// groups per row.
    fn matrix(kind: u32, rows: usize, cols: usize, groups: usize) -> (usize, usize) {
        match kind {
            F16 | BF16 => (rows * cols * 2, 0),
            F32 => (rows * cols * 4, 0),
            INT4 => (rows.div_ceil(16) * up((cols / 32) * 296, 128), 0),
            W25 => (rows * cols / 4, rows * groups * 2),
            MXFP4 => (rows * cols.div_ceil(2), rows * groups),
            other => panic!("payload kind {other:#x}"),
        }
    }

    /// §3: the layout of a record with `n_live` rows and `n_groups` stored scale groups. `pad`
    /// starts every plane on a 128-byte boundary: always for a compact record, and for the dense
    /// record of every kind but W25 and MXFP4, whose dense record is the `.splug` record.
    pub fn planes(l: &Layer, n_live: usize, n_groups: usize, pad: bool) -> Planes {
        let n_cols = if l.col_granule == 1 { n_live } else { l.group_granule * n_groups };
        let mut off = 0usize;
        let mut place = |bytes: usize| {
            let p = (off, bytes);
            off += if pad { up(bytes, 128) } else { bytes };
            p
        };
        let (uc, us) = matrix(l.kind, n_live, l.d_in, l.d_in / l.group_granule.max(1));
        let mut p = Planes { up_codes: place(uc), n_cols, ..Planes::default() };
        if us > 0 {
            p.up_scales = place(us);
        }
        if l.gated {
            p.gate_codes = place(uc);
        }
        let (dc, ds) = matrix(l.kind, l.d_out, n_cols, n_groups);
        p.down_codes = place(dc);
        if matches!(l.kind, W25 | MXFP4) {
            p.down_scales = place(ds);
        }
        p.bytes = off;
        p
    }

    /// §5.5: the active-index table is the prefix sum of the mask.
    pub fn index_table(words: &[u64], group_granule: usize) -> Vec<(u32, u32)> {
        let (mut rows, mut groups, mut out) = (0u32, 0u32, Vec::new());
        for &w in words {
            out.push((rows, groups));
            rows += w.count_ones();
            groups += (0..64 / group_granule).filter(|g| stored(w, *g, group_granule)).count() as u32;
        }
        out.push((rows, groups));
        out
    }

    /// True if scale group `g` of a block has a live unit.
    fn stored(word: u64, g: usize, granule: usize) -> bool {
        (0..granule).any(|i| (word >> (g * granule + i)) & 1 == 1)
    }

    /// §5.6: `(row, column, scale group)` of unit `64·block + bit` in the compact record.
    pub fn locate(word: u64, entry: (u32, u32), bit: usize, group_granule: usize, col_granule: usize) -> (Option<usize>, Option<usize>, Option<usize>) {
        let below = (word & ((1u64 << bit) - 1)).count_ones() as usize;
        let row = ((word >> bit) & 1 == 1).then_some(entry.0 as usize + below);
        let g = bit / group_granule;
        if !stored(word, g, group_granule) {
            return (row, None, None);
        }
        let group = entry.1 as usize + (0..g).filter(|k| stored(word, *k, group_granule)).count();
        let col = if col_granule == 1 { row } else { Some(group * group_granule + bit % group_granule) };
        (row, col, Some(group))
    }
}

const W25: PayloadKind = PayloadKind::W25Q2;
const MX: PayloadKind = PayloadKind::Mxfp4;
const INT4: PayloadKind = PayloadKind::Int4G32T16;

/// A model with a layer of every kind and every structural case: ragged MXFP4 groups, whole
/// W25 blocks, tiled INT4, gated raw experts, a hidden size that is not a multiple of 64.
fn model() -> FixtureSource {
    let layer = |id: u32, kind: PayloadKind, geom: FfnGeom, n: usize| (format!("layers.{id}"), LayerFixture::generate(id, kind, geom, n, 0x77, 0.3));
    FixtureSource::new(vec![
        layer(3, MX, FfnGeom::new(256, 64, 64), 6),
        layer(4, W25, FfnGeom::new(256, 64, 64), 5),
        layer(5, INT4, FfnGeom::new(128, 64, 32), 4),
        layer(7, PayloadKind::RawF16, FfnGeom::new(200, 48, 24), 4),
        layer(8, PayloadKind::RawBf16, FfnGeom::gated(96, 40, 24), 3),
        layer(9, PayloadKind::RawF32, FfnGeom::new(70, 12, 6), 3),
        layer(40, MX, FfnGeom::new(128, 64, 64), 4),
    ])
}

fn census() -> RepackOptions {
    RepackOptions { policy: Policy { census: true, ..Policy::default() }, threads: 2, ..RepackOptions::default() }
}

fn pack(source: &FixtureSource, opts: &RepackOptions) -> Vec<u8> {
    repack_to(source, MaskSource::Scan { epsilon: None }, Cursor::new(Vec::new()), opts).unwrap().0.into_inner()
}

fn nibble(codes: &[u8], row_bytes: usize, r: usize, c: usize) -> u8 {
    let byte = codes[r * row_bytes + c / 2];
    if c % 2 == 0 {
        byte & 0xF
    } else {
        byte >> 4
    }
}

#[test]
fn a_reader_written_from_the_document_reads_the_same_pack() {
    let source = model();
    let blob = pack(&source, &census());
    let view = PackView::parse(&blob).unwrap();
    view.verify().unwrap();

    // §5.2 header, §5.7 footer, and the checksums of §5.8.
    let h = raw::header(&blob);
    assert_eq!(h.header_crc, crc32c::crc32c(&blob[..252]));
    assert_eq!(h.file_bytes, blob.len() as u64);
    assert_eq!((h.flags, h.criterion), (3, 1), "records, lossless; exact zero");
    assert_eq!((h.layer_table_offset, h.layer_count, h.expert_count), (4096, 7, 29));
    assert_eq!(h.expert_table_offset, raw::up(4096 + 7 * 128, 4096) as u64);
    assert_eq!(h.planes_offset, raw::up(h.expert_table_offset as usize + 29 * 32, 4096) as u64);
    assert_eq!(h.records_offset, raw::up(h.index_end as usize, 2 << 20) as u64);
    assert_eq!(h.footer_offset, raw::up(h.records_end as usize, 4096) as u64);
    assert_eq!(h.file_bytes, h.footer_offset + 4096);
    assert_eq!(h.source_id, sparkplug_prune::source::ExpertSource::source_id(&source));
    assert_eq!(h.align_record, 128);
    let foot = &blob[h.footer_offset as usize..];
    assert_eq!(&foot[0..8], b"SPPRMEND");
    assert_eq!((raw::u64le(foot, 8), raw::u32le(foot, 16), raw::u32le(foot, 20)), (h.file_bytes, h.header_crc, crc32c::crc32c(&foot[..20])));
    assert_eq!(foot[24..56], h.records_blake3);
    assert!(foot[56..4096].iter().all(|&b| b == 0) && blob[256..4096].iter().all(|&b| b == 0));
    assert_eq!(*blake3::hash(&blob[4096..h.index_end as usize]).as_bytes(), h.index_blake3);
    assert_eq!(*blake3::hash(&blob[h.records_offset as usize..h.records_end as usize]).as_bytes(), h.records_blake3);
    let layer_table = &blob[4096..4096 + 7 * 128];
    let expert_table = &blob[h.expert_table_offset as usize..h.expert_table_offset as usize + 29 * 32];
    assert_eq!((crc32c::crc32c(layer_table), crc32c::crc32c(expert_table)), (h.layer_table_crc, h.expert_table_crc));

    let (mut plane_cursor, mut record_cursor, mut first, mut total, mut live) = (h.planes_offset, h.index_end, 0u32, 0u64, 0u64);
    let mut seen = (0usize, 0usize, 0usize, 0usize);
    for (li, fixture) in source.fixtures().iter().enumerate() {
        let l = raw::layer(&layer_table[li * 128..(li + 1) * 128]);
        let entry = view.layer(li).unwrap();
        // §5.3: what the layer entry says, against the fixture and against the crate's reader.
        assert_eq!((l.layer_id, l.kind, l.n_experts as usize), (fixture.layer_id, fixture.kind as u32, fixture.experts.len()));
        assert_eq!(FfnGeom { hidden: l.hidden, d_in: l.d_in, d_out: l.d_out, gated: l.gated }, fixture.geom);
        assert_eq!(
            (l.row_granule as usize, l.group_granule, l.col_granule),
            (fixture.kind.row_granule(), fixture.kind.group_granule(), fixture.kind.col_granule())
        );
        assert_eq!(l.aux, if fixture.kind == W25 { 0x8777_7888_7888_7888 } else { 0 });
        let blocks = l.hidden.div_ceil(64);
        assert_eq!((l.mask_stride as usize, l.ait_stride as usize), (raw::up(blocks * 8, 128), raw::up((blocks + 1) * 8, 128)));
        // §5.1: planes follow each other, each on a 4 KiB boundary; records of a layer on 2 MiB.
        assert_eq!(l.mask_offset, plane_cursor);
        assert_eq!(l.ait_offset, raw::up((l.mask_offset + l.n_experts as u64 * l.mask_stride) as usize, 4096) as u64);
        plane_cursor = raw::up((l.ait_offset + l.n_experts as u64 * l.ait_stride) as usize, 4096) as u64;
        assert_eq!(l.first_expert, first);
        first += l.n_experts;
        record_cursor = raw::up(record_cursor as usize, 2 << 20) as u64;
        assert_eq!(l.records_offset, record_cursor);
        let dense = raw::planes(&l, l.hidden, l.hidden / l.group_granule, !matches!(l.kind, raw::W25 | raw::MXFP4));
        assert_eq!(l.dense_record_bytes as usize, dense.bytes);
        let masks = &blob[l.mask_offset as usize..(l.mask_offset + l.n_experts as u64 * l.mask_stride) as usize];
        let tables = &blob[l.ait_offset as usize..(l.ait_offset + l.n_experts as u64 * l.ait_stride) as usize];
        assert_eq!((crc32c::crc32c(masks), crc32c::crc32c(tables)), (l.mask_crc, l.ait_crc));

        let mut layer_live = 0u64;
        for (e, fx) in fixture.experts.iter().enumerate() {
            let x = raw::expert(&expert_table[(l.first_expert as usize + e) * 32..(l.first_expert as usize + e + 1) * 32]);
            let theirs = entry.expert(e as u32).unwrap();
            // §5.5: mask words, bit i of word b is unit 64·b + i, set when live.
            let row = &masks[e * l.mask_stride as usize..(e + 1) * l.mask_stride as usize];
            let words: Vec<u64> = (0..blocks).map(|b| raw::u64le(row, 8 * b)).collect();
            assert!(row[blocks * 8..].iter().all(|&b| b == 0));
            let dead: Vec<usize> = (0..l.hidden).filter(|u| (words[u / 64] >> (u % 64)) & 1 == 0).collect();
            assert_eq!(dead, fx.dead_units, "layer {} expert {e}: a census mask is the planted pattern", l.layer_id);
            assert_eq!(words, theirs.mask_words());
            // §5.5: the index table, `blocks + 1` pairs of u32.
            let row = &tables[e * l.ait_stride as usize..(e + 1) * l.ait_stride as usize];
            let table: Vec<(u32, u32)> = (0..=blocks).map(|b| (raw::u32le(row, 8 * b), raw::u32le(row, 8 * b + 4))).collect();
            assert!(row[(blocks + 1) * 8..].iter().all(|&b| b == 0));
            assert_eq!(table, raw::index_table(&words, l.group_granule));
            assert_eq!(table[blocks], (x.n_live as u32, x.n_groups as u32), "the last entry holds the totals");
            assert_eq!(x.n_live, l.hidden - dead.len());
            // §5.4: flags follow from the counts.
            let flags = (x.n_live == l.hidden) as u32 | ((x.n_live == 0) as u32) << 1 | ((x.n_live == l.group_granule * x.n_groups) as u32) << 2;
            assert_eq!(x.flags, flags);
            assert_eq!(x.source_crc, crc32c::crc32c(&fx.record));
            // §3 and §5.1: the record, where and how large.
            let p = raw::planes(&l, x.n_live, x.n_groups, true);
            assert_eq!(x.record_bytes, p.bytes, "layer {} expert {e}", l.layer_id);
            let at = raw::up(record_cursor as usize, h.align_record as usize) as u64;
            assert_eq!(l.records_offset + x.record_offset, at);
            assert!(blob[record_cursor as usize..at as usize].iter().all(|&b| b == 0), "the gap before a record is zero");
            let rec = &blob[at as usize..at as usize + x.record_bytes];
            record_cursor = at + x.record_bytes as u64;
            assert_eq!(x.record_crc, crc32c::crc32c(rec));
            assert_eq!(Some(rec), theirs.record());
            assert_eq!(
                (x.record_offset, x.record_bytes as u32, x.n_live as u32, x.n_groups as u32, x.flags),
                (theirs.entry.record_offset, theirs.entry.record_bytes, theirs.entry.n_live, theirs.entry.n_groups, theirs.entry.flags)
            );

            // §5.6: find every unit, and its weights, in the compact record.
            let src = &fx.record;
            let (eb, int4) = (if l.kind == raw::F32 { 4 } else { 2 }, l.kind == raw::INT4);
            let stored_rows = x.n_live.div_ceil(16) * 16;
            let (small_up, dense_up) = if int4 {
                (Some(el::int4_decode(&rec[p.up_codes.0..], stored_rows, l.d_in)), Some(el::int4_decode(&src[dense.up_codes.0..], l.hidden, l.d_in)))
            } else {
                (None, None)
            };
            let (small_down, dense_down) = if int4 {
                (Some(el::int4_decode(&rec[p.down_codes.0..], l.d_out, p.n_cols)), Some(el::int4_decode(&src[dense.down_codes.0..], l.d_out, l.hidden)))
            } else {
                (None, None)
            };
            let (mut rows, mut cols) = (0usize, 0usize);
            for unit in 0..l.hidden {
                let (b, i) = (unit / 64, unit % 64);
                let (row, col, group) = raw::locate(words[b], table[b], i, l.group_granule, l.col_granule);
                let crate_says = theirs.locate(unit).unwrap();
                assert_eq!(crate_says, Located { row: row.map(|v| v as u32), col: col.map(|v| v as u32), group: group.map(|v| v as u32) });
                if let Some(r) = row {
                    assert_eq!(r, rows, "rows are the live units in order");
                    rows += 1;
                    match l.kind {
                        raw::MXFP4 | raw::W25 => {
                            let (cb, sb) = if l.kind == raw::MXFP4 { (l.d_in / 2, l.d_in / 32) } else { (l.d_in / 4, l.d_in / 64 * 2) };
                            assert_eq!(rec[p.up_codes.0 + r * cb..][..cb], src[dense.up_codes.0 + unit * cb..][..cb]);
                            assert_eq!(rec[p.up_scales.0 + r * sb..][..sb], src[dense.up_scales.0 + unit * sb..][..sb]);
                        }
                        raw::INT4 => {
                            let (a, d, g) = (small_up.as_ref().unwrap(), dense_up.as_ref().unwrap(), l.d_in / 32);
                            assert_eq!(a.q[r * l.d_in..(r + 1) * l.d_in], d.q[unit * l.d_in..(unit + 1) * l.d_in]);
                            assert_eq!(a.scale[r * g..(r + 1) * g], d.scale[unit * g..(unit + 1) * g]);
                        }
                        _ => {
                            let rb = l.d_in * eb;
                            assert_eq!(rec[p.up_codes.0 + r * rb..][..rb], src[dense.up_codes.0 + unit * rb..][..rb]);
                            if l.gated {
                                assert_eq!(rec[p.gate_codes.0 + r * rb..][..rb], src[dense.gate_codes.0 + unit * rb..][..rb]);
                            }
                        }
                    }
                }
                let Some(c) = col else { continue };
                let group = group.unwrap();
                if l.col_granule == 1 {
                    assert_eq!(c, cols, "columns are the live units in order");
                } else {
                    assert_eq!(c, cols, "columns are the stored groups in order, whole");
                }
                cols += 1;
                for n in 0..l.d_out {
                    match l.kind {
                        raw::MXFP4 => {
                            let (small, big) = (&rec[p.down_codes.0..], &src[dense.down_codes.0..]);
                            assert_eq!(nibble(small, p.n_cols.div_ceil(2), n, c), nibble(big, l.hidden / 2, n, unit));
                            assert_eq!(rec[p.down_scales.0 + n * x.n_groups + group], src[dense.down_scales.0 + n * (l.hidden / 32) + unit / 32]);
                        }
                        raw::W25 => {
                            let (small, big) = (p.down_codes.0 + (n * x.n_groups + group) * 16, dense.down_codes.0 + (n * (l.hidden / 64) + unit / 64) * 16);
                            assert_eq!(rec[small..small + 16], src[big..big + 16]);
                            let (small, big) = (p.down_scales.0 + (n * x.n_groups + group) * 2, dense.down_scales.0 + (n * (l.hidden / 64) + unit / 64) * 2);
                            assert_eq!(rec[small..small + 2], src[big..big + 2]);
                        }
                        raw::INT4 => {
                            let (a, d) = (small_down.as_ref().unwrap(), dense_down.as_ref().unwrap());
                            assert_eq!(a.q[n * p.n_cols + c].to_bits(), d.q[n * l.hidden + unit].to_bits());
                            assert_eq!(a.scale[n * x.n_groups + group].to_bits(), d.scale[n * (l.hidden / 32) + unit / 32].to_bits());
                        }
                        _ => {
                            let (small, big) = (p.down_codes.0 + (n * p.n_cols + c) * eb, dense.down_codes.0 + (n * l.hidden + unit) * eb);
                            assert_eq!(rec[small..small + eb], src[big..big + eb]);
                        }
                    }
                }
            }
            assert_eq!((rows, cols), (x.n_live, p.n_cols));
            if l.kind == raw::MXFP4 && p.n_cols % 2 == 1 {
                let last = p.n_cols.div_ceil(2) - 1;
                assert!((0..l.d_out).all(|n| rec[p.down_codes.0 + n * p.n_cols.div_ceil(2) + last] >> 4 == 0), "the padding nibble of an odd row is zero");
                seen.3 += 1;
            }
            seen.0 += (x.flags & 4 == 0) as usize;
            seen.1 += (x.flags & 2 != 0) as usize;
            seen.2 += (x.flags & 1 != 0) as usize;
            layer_live += x.n_live as u64;
        }
        assert_eq!(l.live_units, layer_live);
        assert_eq!(l.records_bytes, record_cursor - l.records_offset);
        total += (l.n_experts as usize * l.hidden) as u64;
        live += layer_live;
    }
    assert_eq!((h.index_end, h.records_end), (plane_cursor, record_cursor));
    assert_eq!((h.total_units, h.live_units), (total, live));
    assert!(seen.0 > 3 && seen.1 > 0 && seen.2 > 0 && seen.3 > 0, "ragged, empty, dense and odd-width experts all occur: {seen:?}");
}

#[test]
fn everything_is_aligned_for_a_mapping() {
    let source = model();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("experts.spprmask");
    let report = repack(&source, MaskSource::Scan { epsilon: None }, &path, &census()).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), report.header.file_bytes);
    let mapped = MappedPack::open(&path).unwrap();
    let base = mapped.bytes().as_ptr() as usize;
    assert_eq!(base % (2 << 20), 0, "the mapping is placed like a .splug artifact: on a 2 MiB boundary");
    let view = mapped.view().unwrap();
    view.verify().unwrap();
    let h = view.header();
    assert_eq!(
        (h.layer_table_offset % 4096, h.expert_table_offset % 4096, h.planes_offset % 4096, h.footer_offset % 4096, h.file_bytes % 4096),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(h.records_offset % (2 << 20), 0);
    for layer in view.layers() {
        let l = layer.entry();
        assert_eq!((l.mask_offset % 4096, l.ait_offset % 4096, l.records_offset % (2 << 20)), (0, 0, 0));
        assert_eq!((l.mask_stride % 128, l.ait_stride % 128), (0, 0));
        for x in layer.experts() {
            let x = x.unwrap();
            // Mask rows and index rows start on a 128-byte boundary in memory: one coalesced
            // load each, and the mask words are read in place.
            assert_eq!((x.mask_bytes().as_ptr() as usize % 128, x.ait_bytes().as_ptr() as usize % 128), (0, 0));
            assert_eq!(x.mask_words_zero_copy().unwrap(), &x.mask_words()[..]);
            let rec = x.record().unwrap();
            assert_eq!((rec.as_ptr() as usize % 128, rec.len() % 128), (0, 0), "records and their planes sit on 128-byte boundaries");
            assert!(rec.as_ptr() as usize >= base + l.records_offset as usize);
        }
    }
    // A coarser record alignment is honoured.
    let coarse = pack(&source, &RepackOptions { align_record: 4096, ..census() });
    let view = PackView::parse(&coarse).unwrap();
    view.verify().unwrap();
    assert_eq!(view.header().align_record, 4096);
    for layer in view.layers() {
        for x in layer.experts() {
            assert_eq!((layer.entry().records_offset + x.unwrap().entry.record_offset) % 4096, 0);
        }
    }
}

#[test]
fn a_pack_is_deterministic_and_relocatable() {
    let source = model();
    let a = pack(&source, &census());
    for threads in [1, 3, 8] {
        assert!(a == pack(&source, &RepackOptions { threads, ..census() }), "the bytes do not depend on the thread count");
    }
    assert!(a != pack(&source, &RepackOptions { threads: 2, ..RepackOptions::default() }), "another policy is another pack");
    // Every offset is relative to the start of the blob: it reads the same embedded in a larger
    // buffer, as a section of a .splug artifact would be.
    let mut host = vec![0xEEu8; (4 << 20) + a.len() + 4096];
    host[4 << 20..(4 << 20) + a.len()].copy_from_slice(&a);
    let embedded = PackView::parse(&host[4 << 20..(4 << 20) + a.len()]).unwrap();
    embedded.verify().unwrap();
    assert_eq!(embedded.header(), PackView::parse(&a).unwrap().header());
    assert!(PackView::parse(&host[4 << 20..]).is_err(), "the blob ends where its header says");
}

/// Offsets worth damaging: every byte of the regions that hold structure, a sample of the rest.
fn probe_offsets(blob: &[u8], rng: &mut Rng, random: usize) -> Vec<usize> {
    let h = raw::header(blob);
    let mut at: Vec<usize> = (0..256).collect();
    at.extend(4096..4096 + h.layer_count as usize * 128);
    at.extend(h.expert_table_offset as usize..h.expert_table_offset as usize + h.expert_count as usize * 32);
    at.extend(h.footer_offset as usize..h.footer_offset as usize + 64);
    at.extend((0..random).map(|_| rng.below(blob.len())));
    // Boundaries, where an off-by-one in a checked range would hide.
    for edge in [
        256,
        4095,
        4096,
        h.expert_table_offset,
        h.planes_offset,
        h.index_end - 1,
        h.index_end,
        h.records_offset.max(1) - 1,
        h.records_offset,
        h.records_end.max(1) - 1,
        h.records_end,
        h.footer_offset - 1,
        h.footer_offset + 64,
        h.file_bytes - 1,
    ] {
        at.push((edge as usize).min(blob.len() - 1));
    }
    at
}

fn accepted(blob: &[u8]) -> Result<(), PruneError> {
    PackView::parse(blob)?.verify()
}

/// Two small layers: a pack whose records region is two 2 MiB extents, cheap to hash again and
/// again.
fn small_model() -> FixtureSource {
    FixtureSource::new(vec![
        ("layers.3".into(), LayerFixture::generate(3, MX, FfnGeom::new(256, 64, 64), 3, 1, 0.3)),
        ("layers.4".into(), LayerFixture::generate(4, W25, FfnGeom::new(128, 64, 64), 2, 2, 0.3)),
    ])
}

#[test]
fn no_damaged_pack_is_accepted() {
    let mut rng = Rng::new(0xDA);
    let packs = [("with records", pack(&small_model(), &census()), 600), ("masks only", pack(&model(), &RepackOptions { masks_only: true, ..census() }), 4000)];
    for (what, good, random) in packs {
        accepted(&good).unwrap();
        let mut blob = good.clone();
        let offsets = probe_offsets(&good, &mut rng, random);
        assert!(offsets.len() > random + 256 + 64);
        for at in offsets {
            let bit = 1u8 << rng.below(8);
            blob[at] ^= bit;
            assert!(accepted(&blob).is_err(), "{what}: a flipped bit at byte {at} of {} went unnoticed", good.len());
            blob[at] ^= bit;
        }
        assert!(blob == good);
        // Truncated, extended, or empty.
        for len in [0, 1, 255, 256, 4095, 4096, good.len() / 2, good.len() - 4096, good.len() - 1] {
            assert!(accepted(&good[..len]).is_err(), "{what}: truncated to {len}");
        }
        let mut longer = good.clone();
        longer.extend_from_slice(&[0u8; 4096]);
        assert!(matches!(accepted(&longer), Err(PruneError::Truncated(_))), "{what}: trailing bytes");
    }
    // Every bit of every byte of a pack small enough for it: eight pages of masks and tables.
    let good = pack(&small_model(), &RepackOptions { masks_only: true, ..census() });
    assert_eq!(good.len(), 8 * 4096, "header, two tables, two planes per layer, footer");
    let mut blob = good.clone();
    for at in 0..blob.len() {
        for bit in 0..8 {
            blob[at] ^= 1 << bit;
            assert!(accepted(&blob).is_err(), "bit {bit} of byte {at} went unnoticed");
            blob[at] ^= 1 << bit;
        }
    }
    assert!(matches!(accepted(b"SPLUG\r\n\x1a and then some"), Err(PruneError::Truncated(_))));
    assert!(matches!(accepted(&[0x55u8; 8192]), Err(PruneError::BadMagic(_))));
}

/// `[from, from + len)` as a range of a blob of `total` bytes, if it lies inside it.
fn span(total: usize, from: u64, len: u64) -> Option<std::ops::Range<usize>> {
    let end = from.checked_add(len)?;
    (end <= total as u64).then_some(from as usize..end as usize)
}

/// Recomputes every checksum of a pack in place, as a writer with a bug — or an adversary — would:
/// the record checksums of the expert entries, the plane checksums of the layer entries, the two
/// table checksums, the two region hashes, the header checksum and the footer. No field of the
/// blob is trusted: a region that a field places outside the blob is left alone, and so are a
/// layer entry past the first page of the layer table and an expert past the 4,096th of a layer,
/// which no pack of these tests has.
fn reseal(blob: &mut [u8]) {
    let (h, total) = (raw::header(blob), blob.len());
    let layer_entries: Vec<usize> = (0..(h.layer_count as u64).min(32)).map_while(|li| span(total, 4096 + li * 128, 128)).map(|r| r.start).collect();
    if h.flags & 1 == 1 {
        for &at in &layer_entries {
            let (n, first, records_offset) = (raw::u32le(blob, at + 8) as u64, raw::u32le(blob, at + 28) as u64, raw::u64le(blob, at + 64));
            for e in 0..n.min(4096) {
                let Some(entry) = h.expert_table_offset.checked_add((first + e) * 32).and_then(|o| span(total, o, 32)) else { break };
                let x = raw::expert(&blob[entry.clone()]);
                if let Some(record) = records_offset.checked_add(x.record_offset).and_then(|o| span(total, o, x.record_bytes as u64)) {
                    let crc = crc32c::crc32c(&blob[record]);
                    blob[entry.start + 24..entry.start + 28].copy_from_slice(&crc.to_le_bytes());
                }
            }
        }
    }
    for &at in &layer_entries {
        let (n, mask_stride, ait_stride) = (raw::u32le(blob, at + 8) as u64, raw::u32le(blob, at + 40) as u64, raw::u32le(blob, at + 44) as u64);
        let masks = span(total, raw::u64le(blob, at + 48), n * mask_stride).map(|r| crc32c::crc32c(&blob[r]));
        let tables = span(total, raw::u64le(blob, at + 56), n * ait_stride).map(|r| crc32c::crc32c(&blob[r]));
        if let Some(crc) = masks {
            blob[at + 96..at + 100].copy_from_slice(&crc.to_le_bytes());
        }
        if let Some(crc) = tables {
            blob[at + 100..at + 104].copy_from_slice(&crc.to_le_bytes());
        }
    }
    if let Some(r) = span(total, 4096, h.layer_count as u64 * 128) {
        let crc = crc32c::crc32c(&blob[r]);
        blob[232..236].copy_from_slice(&crc.to_le_bytes());
    }
    if let Some(r) = span(total, h.expert_table_offset, h.expert_count as u64 * 32) {
        let crc = crc32c::crc32c(&blob[r]);
        blob[236..240].copy_from_slice(&crc.to_le_bytes());
    }
    if let Some(r) = h.index_end.checked_sub(4096).and_then(|len| span(total, 4096, len)) {
        let index = *blake3::hash(&blob[r]).as_bytes();
        blob[128..160].copy_from_slice(&index);
    }
    if h.flags & 1 == 1 {
        if let Some(r) = h.records_end.checked_sub(h.records_offset).and_then(|len| span(total, h.records_offset, len)) {
            let records = *blake3::hash(&blob[r]).as_bytes();
            blob[160..192].copy_from_slice(&records);
        }
    }
    let crc = crc32c::crc32c(&blob[..252]);
    blob[252..256].copy_from_slice(&crc.to_le_bytes());
    let Some(footer) = span(total, h.footer_offset, 64) else { return };
    let f = footer.start;
    let records: [u8; 32] = blob[160..192].try_into().unwrap();
    blob[f + 16..f + 20].copy_from_slice(&crc.to_le_bytes());
    let foot = crc32c::crc32c(&blob[f..f + 20]);
    blob[f + 20..f + 24].copy_from_slice(&foot.to_le_bytes());
    blob[f + 24..f + 56].copy_from_slice(&records);
}

#[test]
fn a_consistent_looking_pack_with_wrong_contents_is_refused() {
    // Checksums say the bytes are the ones that were written. These packs carry valid checksums
    // over contents that contradict each other; the structural checks must catch them.
    let source = model();
    let good = pack(&source, &census());
    let h = raw::header(&good);
    let l0 = raw::layer(&good[4096..4096 + 128]);
    let et = h.expert_table_offset as usize;
    let tampered = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        edit(&mut b);
        reseal(&mut b);
        accepted(&b)
    };
    assert!(tampered(&|_| {}).is_ok(), "resealing an untouched pack changes nothing");
    type Edit = Box<dyn Fn(&mut Vec<u8>)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("an expert that claims one live unit more than its mask has", Box::new(move |b| b[et + 32 + 12] ^= 1)),
        ("an expert that claims another group count", Box::new(move |b| b[et + 32 + 16] ^= 1)),
        ("an expert with a flag its counts do not imply", Box::new(move |b| b[et + 32 + 20] ^= 4)),
        ("a record size that is not what the mask implies", Box::new(move |b| b[et + 32 + 9] ^= 1)),
        ("a record that is not where the layout puts it", Box::new(move |b| b[et + 32] ^= 0x80)),
        ("an index table that is not the prefix sum of its mask", Box::new(move |b| b[l0.ait_offset as usize + l0.ait_stride as usize + 8] ^= 1)),
        ("a mask bit flipped under an unchanged index table", Box::new(move |b| b[l0.mask_offset as usize + l0.mask_stride as usize + 1] ^= 2)),
        ("non-zero padding after a mask row", Box::new(move |b| b[l0.mask_offset as usize + 127] = 1)),
        ("a layer that claims more live units than its experts have", Box::new(|b| b[4096 + 88] ^= 1)),
        ("a layer with one expert fewer than the planes hold", Box::new(|b| b[4096 + 8] ^= 1)),
        ("a layer of another hidden size", Box::new(|b| b[4096 + 12] ^= 0x40)),
        ("a layer of another payload kind", Box::new(|b| b[4096 + 4] = 18)),
        ("a layer with a wrong granule", Box::new(|b| b[4096 + 112] = 32)),
        ("two layers with the same id", Box::new(|b| b.copy_within(4096..4096 + 4, 4096 + 128))),
        ("a layer whose records start elsewhere", Box::new(|b| b[4096 + 66] ^= 0x20)),
        ("a header with other totals", Box::new(|b| b[208] ^= 1)),
        ("a header whose index ends elsewhere", Box::new(|b| b[88 + 1] ^= 0x10)),
        ("a header whose records end elsewhere", Box::new(|b| b[104] ^= 0x80)),
        ("an unknown header flag", Box::new(|b| b[32] |= 0x40)),
        ("a record alignment that is not a power of two", Box::new(|b| b[240] = 0xC0)),
        ("a footer that sits elsewhere", Box::new(|b| b[216 + 1] ^= 0x10)),
    ];
    for (what, edit) in &cases {
        assert!(tampered(edit.as_ref()).is_err(), "{what}: accepted");
    }
    // A lossless flag is a claim about the source, which no pack can carry proof of: it is the
    // parity check that holds a pack to it (tests/parity.rs, `verify`).
    let mut claims = pack(&source, &RepackOptions { masks_only: true, ..census() });
    claims[32] &= !2;
    reseal(&mut claims);
    assert!(accepted(&claims).is_ok() && !PackView::parse(&claims).unwrap().header().is_lossless());
}

/// Recomputes the header CRC and the footer's copy of it, and nothing else.
fn reseal_header(blob: &mut [u8]) {
    let crc = crc32c::crc32c(&blob[..252]);
    blob[252..256].copy_from_slice(&crc.to_le_bytes());
    let f = raw::u64le(blob, 216) as usize;
    if f.checked_add(64).is_some_and(|end| end <= blob.len()) {
        blob[f + 16..f + 20].copy_from_slice(&crc.to_le_bytes());
        let foot = crc32c::crc32c(&blob[f..f + 20]);
        blob[f + 20..f + 24].copy_from_slice(&foot.to_le_bytes());
    }
}

#[test]
fn offsets_and_counts_that_would_wrap_are_refused() {
    // Fields of a blob are not trusted. A crafted value near 2^64 must be refused by a
    // comparison, never reach an addition or a rounding that wraps (or, with overflow checks,
    // panics). Every pack here carries valid checksums.
    let good = pack(&small_model(), &census());
    assert!(raw::header(&good).flags & 1 == 1, "a pack with records");
    let parsed = |edit: &dyn Fn(&mut Vec<u8>), seal: &dyn Fn(&mut [u8])| {
        let mut b = good.clone();
        edit(&mut b);
        seal(&mut b);
        PackView::parse(&b).map(|_| ())
    };
    assert!(parsed(&|_| {}, &reseal_header).is_ok() && parsed(&|_| {}, &reseal).is_ok());

    let max = u64::MAX.to_le_bytes();
    // Header regions that end, or lie, beyond anything addressable.
    for (what, at) in [
        ("index_end", 88usize),
        ("records_offset", 96),
        ("records_end", 104),
        ("footer_offset", 216),
        ("file_bytes", 24),
        ("expert_table_offset", 64),
        ("planes_offset", 80),
    ] {
        assert!(parsed(&|b| b[at..at + 8].copy_from_slice(&max), &reseal_header).is_err(), "{what} = 2^64 − 1: accepted");
        assert!(parsed(&|b| b[at + 7] |= 0x40, &reseal_header).is_err(), "{what} + 2^62: accepted");
    }
    // Counts that make a table larger than the blob.
    for (what, at) in [("layer_count", 56usize), ("expert_count", 72)] {
        assert!(parsed(&|b| b[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes()), &reseal_header).is_err(), "{what} = 2^32 − 1: accepted");
    }

    // A layer entry with more live units than units, and a header that agrees with it: the sums
    // match, and the pruned-unit count of such a pack would be negative.
    let l0 = raw::layer(&good[4096..4096 + 128]);
    let (units, header_live) = (l0.n_experts as u64 * l0.hidden as u64, raw::u64le(&good, 224));
    let live0 = raw::u64le(&good, 4096 + 88);
    let overfull = |b: &mut Vec<u8>| {
        b[4096 + 88..4096 + 96].copy_from_slice(&(units + 7).to_le_bytes());
        b[224..232].copy_from_slice(&(header_live - live0 + units + 7).to_le_bytes());
    };
    assert!(parsed(&overfull, &reseal).is_err(), "a layer with more live units than units: accepted");
    // The same for a layer whose live count is near 2^64: the sum over the layers must not wrap.
    let huge = |b: &mut Vec<u8>| {
        b[4096 + 88..4096 + 96].copy_from_slice(&max);
        b[224..232].copy_from_slice(&header_live.wrapping_sub(live0).wrapping_add(u64::MAX).to_le_bytes());
    };
    assert!(parsed(&huge, &reseal).is_err(), "a live count of 2^64 − 1: accepted");

    // A record offset near 2^64 in an expert entry, and a record size that reaches past the blob.
    let et = raw::header(&good).expert_table_offset as usize;
    let far = |b: &mut Vec<u8>| b[et..et + 8].copy_from_slice(&max);
    let long = |b: &mut Vec<u8>| b[et + 8..et + 12].copy_from_slice(&u32::MAX.to_le_bytes());
    for (what, edit) in [("record_offset = 2^64 − 1", &far as &dyn Fn(&mut Vec<u8>)), ("record_bytes = 2^32 − 1", &long)] {
        let mut b = good.clone();
        edit(&mut b);
        reseal(&mut b);
        assert!(accepted(&b).is_err(), "{what}: accepted");
        // Reading the expert is refused too, without the verifier.
        if let Ok(view) = PackView::parse(&b) {
            assert!(view.layer(0).unwrap().expert(0).is_err(), "{what}: the expert was handed out");
        }
    }

    // A decoded header is a plain record; its helpers do not trust it either.
    let mut h = good[..256].to_vec();
    h[224..232].copy_from_slice(&max);
    let crc = crc32c::crc32c(&h[..252]);
    h[252..256].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(mask::PackHeader::decode(&h).unwrap().pruned_units(), 0);
}

/// Reads a blob the way a loader that skipped the verifier would: every table, every mask, every
/// index entry, every record, and one evaluation of every expert that decodes. Returns whether
/// the blob parsed and whether it verified, or what a verified pack failed to deliver: every
/// expert of a pack that verifies must locate its units and, with records, decode and evaluate.
fn read_everything(blob: &[u8]) -> Result<(bool, bool), String> {
    let Ok(view) = PackView::parse(blob) else { return Ok((false, false)) };
    let verified = view.verify().is_ok();
    let _ = (view.stored_record_bytes(), describe_pack(&view), view.header().pruned_units());
    for layer in view.layers() {
        let entry = *layer.entry();
        let _ = (entry.blocks(), entry.total_units(), entry.pruned_units());
        let owed = |e: u32, what: &str| format!("a verified pack: expert {e} of layer {}: {what}", entry.layer_id);
        for e in 0..entry.n_experts {
            let Ok(x) = layer.expert(e) else {
                if verified {
                    return Err(owed(e, "not handed out"));
                }
                continue;
            };
            let (words, ait) = (x.mask_words(), x.ait());
            let (plan, mask) = (x.plan(), x.live_mask());
            let _ = (x.mask_words_zero_copy(), x.mask_bytes().len(), x.ait_bytes().len());
            let hidden = entry.geom.hidden;
            for unit in [0, 1, 31, 32, 63, 64, hidden / 2, hidden.saturating_sub(1), hidden] {
                let located = x.locate(unit);
                if verified && located.is_ok() != (unit < hidden) {
                    return Err(owed(e, "a unit located outside the layer, or not located inside it"));
                }
            }
            if verified {
                let (Ok(plan), Ok(mask)) = (plan, mask) else { return Err(owed(e, "no plan or no mask")) };
                if plan.ait() != ait || mask.words() != words.as_slice() || plan.n_live() != x.entry.n_live as usize {
                    return Err(owed(e, "tables that disagree with the mask"));
                }
                if x.record().is_some() != view.header().has_records() {
                    return Err(owed(e, "a record in a pack without records, or none in a pack with them"));
                }
            }
            let (Some(record), Ok(spec)) = (x.record(), spec_for(x.kind, x.geom)) else { continue };
            match PrunedExpert::new(spec, record, &words, &ait) {
                Ok(expert) if x.geom.d_in <= 4096 => {
                    let y = expert.forward(&vec![0.5; x.geom.d_in], 0.25).map_err(|err| owed(e, &format!("does not evaluate: {err}")))?;
                    assert_eq!(y.len(), x.geom.d_out);
                }
                Ok(_) => {}
                Err(err) if verified => return Err(owed(e, &format!("does not decode: {err}"))),
                Err(_) => {}
            }
        }
    }
    Ok((true, verified))
}

/// The four classes of a layer row of [`describe_pack`]: dense, aligned, in need of the index,
/// empty — and the expert count of the row.
fn described_classes(text: &str) -> Vec<(u32, [u32; 4])> {
    let rows = text.lines().filter_map(|line| {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        let layer_row = cells.len() == 13 && cells[1].parse::<u32>().is_ok();
        layer_row.then(|| (cells[3].parse().unwrap(), [6, 7, 8, 9].map(|c| cells[c].parse().unwrap())))
    });
    rows.collect()
}

#[test]
fn a_pack_is_described_without_trusting_its_flags() {
    // `inspect` describes a pack that parsed, verified or not: it is the tool one points at a
    // pack that something is wrong with. Every expert is counted in exactly one class, whatever
    // its flags say; counting an expert that claims to be both dense and empty twice once made
    // the fourth class negative.
    let good = pack(&small_model(), &census());
    let h = raw::header(&good);
    let et = h.expert_table_offset as usize;
    let layers: Vec<raw::Layer> = (0..h.layer_count as usize).map(|i| raw::layer(&good[4096 + i * 128..4096 + i * 128 + 128])).collect();
    let classes_of = |blob: &[u8]| -> Vec<(u32, [u32; 4])> {
        // Dense before empty before aligned: bit 0, else bit 1, else bit 2, else none of them.
        let class = |flags: u32| [flags & 1 == 1, flags & 7 == 4, flags & 7 == 0, flags & 3 == 2];
        let count = |l: &raw::Layer| {
            let flags = (0..l.n_experts).map(|e| raw::expert(&blob[et + (l.first_expert + e) as usize * 32..][..32]).flags);
            flags.fold([0u32; 4], |acc, f| [0, 1, 2, 3].map(|c| acc[c] + class(f)[c] as u32))
        };
        layers.iter().map(|l| (l.n_experts, count(l))).collect()
    };
    let view = PackView::parse(&good).unwrap();
    let described = described_classes(&describe_pack(&view).unwrap());
    assert_eq!(described, classes_of(&good));
    assert!(described.len() == 2 && described.iter().all(|(n, c)| c.iter().sum::<u32>() == *n));
    assert!(described.iter().any(|(_, c)| c[2] > 0) && described.iter().any(|(_, c)| c[0] > 0), "experts that need the index, and dense ones");

    for flags in [1u8, 2, 3, 4, 5, 6, 7, 0] {
        let mut b = good.clone();
        (0..h.expert_count as usize).for_each(|e| b[et + e * 32 + 20] = flags);
        reseal(&mut b);
        let view = PackView::parse(&b).unwrap();
        assert!(view.verify().is_err(), "flags {flags:#x} on every expert: verified");
        let described = described_classes(&describe_pack(&view).unwrap());
        assert_eq!(described, classes_of(&b), "flags {flags:#x}");
        assert!(described.iter().all(|(n, c)| c.iter().sum::<u32>() == *n), "flags {flags:#x}: an expert in two classes, or in none");
    }
}

/// One edit of a field, a mask, an index table or a record of a pack: a flipped bit, an extreme
/// value, or a value that is off by a little. `good` is the undamaged pack, which says where the
/// fields are.
fn damage(blob: &mut [u8], good: &[u8], rng: &mut Rng) {
    let h = raw::header(good);
    let (li, ei) = (rng.below(h.layer_count as usize), rng.below(h.expert_count as usize));
    let l = raw::layer(&good[4096 + li * 128..4096 + li * 128 + 128]);
    let e = rng.below(l.n_experts as usize) as u64;
    // (offset, width) of a field somewhere in the structure.
    let (at, width) = match rng.below(6) {
        0 => {
            let fields = [
                (24, 8),
                (32, 8),
                (40, 4),
                (44, 4),
                (48, 8),
                (56, 4),
                (64, 8),
                (72, 4),
                (80, 8),
                (88, 8),
                (96, 8),
                (104, 8),
                (208, 8),
                (216, 8),
                (224, 8),
                (240, 4),
            ];
            fields[rng.below(fields.len())]
        }
        1 => {
            let fields = [
                (0, 4),
                (4, 4),
                (8, 4),
                (12, 4),
                (16, 4),
                (20, 4),
                (24, 4),
                (28, 4),
                (32, 4),
                (36, 4),
                (40, 4),
                (44, 4),
                (48, 8),
                (56, 8),
                (64, 8),
                (72, 8),
                (80, 8),
                (88, 8),
                (104, 8),
                (112, 4),
            ];
            let (o, w) = fields[rng.below(fields.len())];
            (4096 + li * 128 + o, w)
        }
        2 => {
            let fields = [(0, 8), (8, 4), (12, 4), (16, 4), (20, 4), (24, 4), (28, 4)];
            let (o, w) = fields[rng.below(fields.len())];
            (h.expert_table_offset as usize + ei * 32 + o, w)
        }
        3 => ((l.mask_offset + e * l.mask_stride) as usize + rng.below(l.mask_stride as usize / 8) * 8, 8),
        4 => ((l.ait_offset + e * l.ait_stride) as usize + rng.below(l.ait_stride as usize / 4) * 4, 4),
        _ if h.records_end > h.records_offset => (h.records_offset as usize + rng.below((h.records_end - h.records_offset) as usize), 1),
        _ => (192 + rng.below(16), 1),
    };
    let old = (0..width).fold(0u64, |v, i| v | (blob[at + i] as u64) << (8 * i));
    let new = match rng.below(8) {
        0 => old ^ (1 << rng.below(8 * width)),
        1 => u64::MAX,
        2 => 0,
        3 => old.wrapping_add(1),
        4 => old.wrapping_sub(1),
        5 => old.wrapping_add([8, 32, 64, 128, 4096, 2 << 20][rng.below(6)]),
        6 => 1 << (8 * width - 1 - rng.below(3)),
        _ => rng.next_u64(),
    };
    for i in 0..width {
        blob[at + i] = (new >> (8 * i)) as u8;
    }
}

#[test]
fn no_resealed_damage_makes_a_reader_panic() {
    // Checksums stop accidents. This is the other case: a pack whose every checksum is valid over
    // damaged contents. The verifier may accept it only if it is evaluable, and no reader may
    // panic on it, verified or not: offsets are compared before they are added, indices are
    // bounded before they are used.
    let one = |kind: PayloadKind, geom: FfnGeom| FixtureSource::new(vec![("layers.3".to_string(), LayerFixture::generate(3, kind, geom, 4, 5, 0.3))]);
    let sources = [
        one(MX, FfnGeom::new(256, 64, 64)),
        one(W25, FfnGeom::new(256, 64, 64)),
        one(INT4, FfnGeom::new(128, 64, 32)),
        one(PayloadKind::RawBf16, FfnGeom::gated(96, 40, 24)),
        one(PayloadKind::RawF32, FfnGeom::new(70, 12, 6)),
        small_model(),
    ];
    let mut rng = Rng::new(0xF0_22);
    let (mut probes, mut parsed, mut verified) = (0u32, 0u32, 0u32);
    for (si, source) in sources.iter().enumerate() {
        for masks_only in [false, true] {
            let good = pack(source, &RepackOptions { masks_only, ..census() });
            assert_eq!(read_everything(&good), Ok((true, true)));
            // A probe copies the pack and hashes it again; two layers with records are 4 MiB of it.
            let rounds = if si == sources.len() - 1 && !masks_only { 300 } else { 2000 };
            for round in 0..rounds {
                let mut blob = good.clone();
                for _ in 0..1 + rng.below(3) {
                    damage(&mut blob, &good, &mut rng);
                }
                reseal(&mut blob);
                let what = format!("source {si}, masks only {masks_only}, round {round}");
                let Ok(outcome) = std::panic::catch_unwind(|| read_everything(&blob)) else { panic!("{what}: a reader panicked on a damaged pack") };
                let (p, v) = outcome.unwrap_or_else(|owed| panic!("{what}: {owed}"));
                probes += 1;
                parsed += p as u32;
                verified += v as u32;
            }
        }
    }
    // The damage must reach past the header checks to mean anything, and most of it must be
    // caught: what verifies is an edit of a field that carries no structure (an id, a flag, a
    // source checksum) or one that restored the value it replaced.
    assert!(probes >= 20_000 && parsed * 3 > probes, "{parsed} of {probes} damaged packs parsed");
    assert!(verified * 4 < probes, "{verified} of {probes} damaged packs verified");
}

#[test]
fn the_index_of_the_whole_reference_model_is_seventeen_megabytes() {
    // 28 routed layers and the drafter block, 512 experts of 4,096 hidden units each: what the
    // masks and index tables of the reference model cost on disk, and per visited expert.
    let geom = FfnGeom::NEMOCHONK_EXPERT;
    let blocks = [3u32, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37];
    let mut specs: Vec<LayerSpec> = blocks.iter().map(|&b| LayerSpec { layer_id: b, kind: W25, geom, n_experts: 512, aux: 0x8777_7888_7888_7888 }).collect();
    specs.push(LayerSpec { layer_id: 40, kind: MX, geom, n_experts: 512, aux: 0 });
    let mut w = PackWriter::new(Cursor::new(Vec::new()), &specs, PackOptions { store_records: false, ..PackOptions::default() }).unwrap();
    let mut rng = Rng::new(0x1D);
    let mut pruned = 0u64;
    for s in &specs {
        for _ in 0..s.n_experts {
            // Whole 64-unit blocks, which both kinds can drop.
            let dead: Vec<usize> = (0..64).filter(|_| rng.uniform() < 0.02).flat_map(|b| b * 64..(b + 1) * 64).collect();
            pruned += dead.len() as u64;
            w.push(&PrunePlan::new(s.kind, s.geom, LiveMask::from_dead_indices(4096, dead)).unwrap(), None, 0).unwrap();
        }
    }
    let (out, header) = w.finish().unwrap();
    let blob = out.into_inner();
    accepted(&blob).unwrap();
    assert_eq!((mask::mask_stride(4096), mask::ait_stride(4096)), (512, 640), "1,152 B of index per visit of an expert that needs it");
    assert_eq!((header.layer_count, header.expert_count, header.total_units), (29, 14_848, 60_817_408));
    assert_eq!(header.pruned_units(), pruned);
    // One page of header, one of layer table, 116 of expert table, 29 × (64 + 80) of planes, one
    // of footer.
    assert_eq!(header.planes_offset, 4096 * (1 + 1 + 116));
    assert_eq!(blob.len(), 4096 * (1 + 1 + 116 + 29 * (64 + 80) + 1));
    assert_eq!(blob.len(), 17_592_320);
}

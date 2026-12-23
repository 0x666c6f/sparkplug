//! `ImageBuilder`: a small `.splug` file assembled in memory from descriptors and bytes, with every
//! table, alignment and checksum of WEIGHT_FORMAT.md §3 — what the converter writes, without a
//! checkpoint behind it. For tests and tools that need an artifact of a few tensors (ADR-013: the
//! MXFP4-S2 and EAGLE-3 codecs); `MemStore::from_bytes` and `MmapStore` read the result.
use sparkplug_core::weights::TensorDesc;
use sparkplug_core::{ArchId, RecipeId};

use crate::checksum::{blake3, crc32c};
use crate::header::*;
use crate::tables::{encode_tensor, SectionEntry, SectionKind};
use crate::FormatError;

/// One tensor to place: `desc` gives everything but `offset`, `section_index` and `crc32c`, which
/// the builder computes; `desc.bytes` must equal `bytes.len()`.
#[derive(Debug, Clone)]
struct Placed {
    desc: TensorDesc,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
struct Section {
    kind: SectionKind,
    index: u32,
    flags: u32,
    tensors: Vec<Placed>,
}

/// Builds a `.splug` image: metadata sections in the index region, payload sections on 2 MiB
/// boundaries, tensors on 4 KiB boundaries inside them, then the footer.
#[derive(Debug, Clone)]
pub struct ImageBuilder {
    arch: ArchId,
    recipe: RecipeId,
    flags: u64,
    meta: Vec<(SectionKind, Vec<u8>)>,
    sections: Vec<Section>,
}

fn up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

impl ImageBuilder {
    pub fn new(arch: ArchId, recipe: RecipeId) -> ImageBuilder {
        ImageBuilder { arch, recipe, flags: 0, meta: Vec::new(), sections: Vec::new() }
    }

    /// Header flags (`FLAG_HAS_MTP`, …), stored as given.
    pub fn flags(mut self, flags: u64) -> ImageBuilder {
        self.flags = flags;
        self
    }

    /// A metadata section (`META_*`), stored in the index region.
    pub fn meta(&mut self, kind: SectionKind, blob: Vec<u8>) -> Result<(), FormatError> {
        if !kind.is_meta() {
            return Err(FormatError::Invalid(format!("{} is not a metadata section", kind.name())));
        }
        self.meta.push((kind, blob));
        Ok(())
    }

    /// A payload section; returns the handle `tensor` takes.
    pub fn section(&mut self, kind: SectionKind, index: u32, flags: u32) -> Result<usize, FormatError> {
        if kind.is_meta() {
            return Err(FormatError::Invalid(format!("{} is a metadata section", kind.name())));
        }
        self.sections.push(Section { kind, index, flags, tensors: Vec::new() });
        Ok(self.sections.len() - 1)
    }

    /// Appends a tensor to payload section `section`.
    pub fn tensor(&mut self, section: usize, desc: TensorDesc, bytes: Vec<u8>) -> Result<(), FormatError> {
        if desc.bytes != bytes.len() as u64 {
            return Err(FormatError::Invalid(format!("{}: descriptor says {} bytes, given {}", desc.name, desc.bytes, bytes.len())));
        }
        if desc.name.len() > u16::MAX as usize {
            return Err(FormatError::Invalid("tensor name longer than 65,535 bytes".into()));
        }
        let s = self.sections.get_mut(section).ok_or_else(|| FormatError::Invalid(format!("no payload section {section}")))?;
        s.tensors.push(Placed { desc, bytes });
        Ok(())
    }

    /// The finished file.
    pub fn build(&self) -> Result<Vec<u8>, FormatError> {
        let page = ALIGN_TENSOR;
        let n_sections = self.meta.len() + self.sections.len();
        if n_sections > usize::from(u16::MAX) + 1 {
            return Err(FormatError::Invalid(format!("{n_sections} sections, and a tensor names one of 65,536")));
        }
        let n_tensors: usize = self.sections.iter().map(|s| s.tensors.len()).sum();
        let section_table_offset = page;
        let tensor_table_offset = section_table_offset + 64 * n_sections as u64;
        let string_table_offset = tensor_table_offset + 128 * n_tensors as u64;
        let mut strings = Vec::new();
        let mut name_offs = Vec::new();
        for t in self.sections.iter().flat_map(|s| &s.tensors) {
            name_offs.push(strings.len() as u32);
            strings.extend_from_slice(t.desc.name.as_bytes());
            strings.push(0);
        }
        // A string table is never empty: `decode_tensor` reads the byte after each name.
        if strings.is_empty() {
            strings.push(0);
        }
        let mut index_used_bytes = string_table_offset + strings.len() as u64;
        let mut at = up(index_used_bytes, page);
        let mut meta_at = Vec::new();
        for (_, blob) in &self.meta {
            meta_at.push(at);
            index_used_bytes = at + blob.len() as u64;
            at = up(at + blob.len().max(1) as u64, page);
        }
        let payload_offset = up(at, ALIGN_SECTION);

        // Payload placement.
        let mut sec_off = Vec::new();
        let mut sec_bytes = Vec::new();
        let mut placed: Vec<Vec<u64>> = Vec::new();
        let mut cursor = payload_offset;
        for s in &self.sections {
            let start = up(cursor, ALIGN_SECTION);
            let mut off = start;
            let mut offs = Vec::new();
            for t in &s.tensors {
                off = up(off, page);
                offs.push(off);
                off += t.bytes.len() as u64;
            }
            let bytes = up(off - start, page).max(page);
            sec_off.push(start);
            sec_bytes.push(bytes);
            placed.push(offs);
            cursor = start + bytes;
        }
        let footer_offset = up(cursor, page);
        let file_bytes = footer_offset + FOOTER_BYTES as u64;
        let mut file = vec![0u8; file_bytes as usize];

        for (si, s) in self.sections.iter().enumerate() {
            for (t, &off) in s.tensors.iter().zip(&placed[si]) {
                file[off as usize..off as usize + t.bytes.len()].copy_from_slice(&t.bytes);
            }
        }
        // Section table: metadata first, then payload; tensors name their payload section by index.
        let mut entries = Vec::new();
        for ((kind, blob), &off) in self.meta.iter().zip(&meta_at) {
            file[off as usize..off as usize + blob.len()].copy_from_slice(blob);
            entries.push(SectionEntry {
                kind: *kind as u32,
                index: 0,
                offset: off,
                bytes: blob.len() as u64,
                crc32c: crc32c(blob),
                flags: 0,
                blake3: blake3(blob),
            });
        }
        let mut digests = Vec::new();
        for (si, s) in self.sections.iter().enumerate() {
            let (off, bytes) = (sec_off[si], sec_bytes[si]);
            let d = blake3(&file[off as usize..(off + bytes) as usize]);
            digests.extend_from_slice(&d);
            entries.push(SectionEntry { kind: s.kind as u32, index: s.index, offset: off, bytes, crc32c: 0, flags: s.flags, blake3: d });
        }
        for (i, e) in entries.iter().enumerate() {
            let o = section_table_offset as usize + 64 * i;
            file[o..o + 64].copy_from_slice(&e.encode());
        }
        let mut ti = 0usize;
        for (si, s) in self.sections.iter().enumerate() {
            for (t, &off) in s.tensors.iter().zip(&placed[si]) {
                let mut d = t.desc.clone();
                d.offset = off;
                d.section_index = (self.meta.len() + si) as u16;
                d.crc32c = crc32c(&t.bytes);
                let o = tensor_table_offset as usize + 128 * ti;
                file[o..o + 128].copy_from_slice(&encode_tensor(&d, name_offs[ti]));
                ti += 1;
            }
        }
        let so = string_table_offset as usize;
        file[so..so + strings.len()].copy_from_slice(&strings);

        let payload_blake3 = blake3(&digests);
        let index_blake3 = blake3(&file[page as usize..payload_offset as usize]);
        let header = FileHeader {
            version_major: VERSION_MAJOR,
            version_minor: VERSION_MINOR,
            file_bytes,
            flags: self.flags,
            arch_id: self.arch.0,
            recipe_id: self.recipe.0,
            section_table_offset,
            section_count: n_sections as u32,
            tensor_table_offset,
            tensor_count: n_tensors as u32,
            string_table_offset,
            string_table_bytes: strings.len() as u64,
            payload_offset,
            index_used_bytes,
            align_tile: ALIGN_TILE as u32,
            align_tensor: ALIGN_TENSOR as u32,
            align_section: ALIGN_SECTION as u32,
            checksum_kind: CHECKSUM_CRC32C | CHECKSUM_BLAKE3,
            index_blake3,
            payload_blake3,
            uuid: payload_blake3[..16].try_into().unwrap(),
            created_unix_s: 0,
            footer_offset,
            header_crc32c: 0,
        };
        let hb = header.encode();
        let header_crc = u32::from_le_bytes(hb[252..256].try_into().unwrap());
        file[..256].copy_from_slice(&hb);
        let footer = FileFooter { file_bytes, header_crc32c: header_crc, payload_blake3 };
        file[footer_offset as usize..].copy_from_slice(&footer.encode());
        Ok(file)
    }
}

/// A descriptor with the fields a codec chooses; the builder fills offset, section and CRC.
#[allow(clippy::too_many_arguments)]
pub fn desc(name: &str, role: u16, layer: u16, format: u16, shape: &[u32], bytes: u64) -> TensorDesc {
    TensorDesc {
        name: name.to_string(),
        role,
        layer,
        format,
        section_index: 0,
        rank: shape.len() as u16,
        offset: 0,
        bytes,
        shape: std::array::from_fn(|i| shape.get(i).copied().unwrap_or(0)),
        group: 0,
        tile_rows: 0,
        stride_bytes: 0,
        sub_offsets: [0; 4],
        aux: 0,
        crc32c: 0,
        flags: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::SECTION_HOT;
    use crate::MemStore;
    use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, WeightStore};

    fn image() -> Vec<u8> {
        let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::MXFP4).flags(FLAG_HAS_MTP);
        b.meta(SectionKind::MetaParams, br#"{"dim": 64}"#.to_vec()).unwrap();
        let mtp = b.section(SectionKind::Mtp, 0, SECTION_HOT).unwrap();
        let norms: Vec<u8> = (0..6 * 64 * 2).map(|i| i as u8).collect();
        b.tensor(mtp, desc("mtp.norms", TensorRole::MtpNorms as u16, 40, TensorFormat::RawBf16 as u16, &[6, 64], norms.len() as u64), norms).unwrap();
        let taps: Vec<u8> = [2u32, 20, 39].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.tensor(mtp, desc("mtp.eagle3.taps", TensorRole::MtpTaps as u16, 40, TensorFormat::RawU32 as u16, &[3], 12), taps).unwrap();
        let ex = b.section(SectionKind::Experts, 3, 0).unwrap();
        let mut e = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, TensorFormat::Mxfp4 as u16, &[2, 64, 32], 2 * 4096);
        e.stride_bytes = 4096;
        b.tensor(ex, e, vec![7u8; 2 * 4096]).unwrap();
        b.build().unwrap()
    }

    #[test]
    fn a_built_image_passes_the_full_reader_checks() {
        let bytes = image();
        let s = MemStore::from_bytes(&bytes).unwrap();
        assert_eq!(s.tensors().len(), 3);
        assert_eq!(s.metadata(MetaKind::Params).unwrap(), br#"{"dim": 64}"#);
        let t = s.tensor(TensorRole::MtpTaps, Some(40)).unwrap();
        assert_eq!(t.host, &[2, 0, 0, 0, 20, 0, 0, 0, 39, 0, 0, 0]);
        assert_eq!(t.desc.crc32c, crc32c(t.host));
        let a = s.artifact();
        assert_eq!(a.header.payload_offset % ALIGN_SECTION, 0);
        let params = a.meta_section(MetaKind::Params).unwrap();
        assert_eq!(a.header.index_used_bytes, params.offset + params.bytes, "the end of the last metadata blob (§3.1)");
        assert!(a.sections.iter().filter(|x| !x.kind().unwrap().is_meta()).all(|x| x.offset % ALIGN_SECTION == 0));
        assert!(s.tensors().iter().all(|t| t.offset % ALIGN_TENSOR == 0));
    }

    #[test]
    fn a_flipped_index_byte_or_a_bad_descriptor_is_rejected() {
        let mut bytes = image();
        bytes[4096 + 70] ^= 1;
        assert!(matches!(MemStore::from_bytes(&bytes), Err(FormatError::Checksum(_))));
        // Expert bytes ≠ shape[0] × stride: the reader's expert rule.
        let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::MXFP4);
        let ex = b.section(SectionKind::Experts, 0, 0).unwrap();
        let mut e = desc("blk.0.moe.experts", TensorRole::MoeExperts as u16, 0, TensorFormat::Mxfp4 as u16, &[3, 64, 32], 8192);
        e.stride_bytes = 4096;
        b.tensor(ex, e, vec![0; 8192]).unwrap();
        assert!(matches!(MemStore::from_bytes(&b.build().unwrap()), Err(FormatError::Invalid(_))));
        assert!(b.tensor(ex, desc("x", 1, 0, 1, &[2], 4), vec![0; 3]).is_err());
    }

    /// The tensors of the last one named the first: a descriptor has 16 bits for its section.
    #[test]
    fn more_sections_than_a_descriptor_can_name_are_refused() {
        let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::MXFP4);
        b.meta(SectionKind::MetaParams, b"{}".to_vec()).unwrap();
        for i in 0..1 << 16 {
            b.section(SectionKind::Experts, i, 0).unwrap();
        }
        assert!(matches!(b.build(), Err(FormatError::Invalid(m)) if m.starts_with("65537 sections")));
    }
}

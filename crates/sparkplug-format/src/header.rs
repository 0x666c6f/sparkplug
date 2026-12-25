//! `FileHeader` (256 B at offset 0) and `FileFooter` (64 B) — WEIGHT_FORMAT.md §3.1, §3.4.
use crate::checksum::crc32c;
use crate::FormatError;

pub const MAGIC: [u8; 8] = *b"SPLUG\r\n\x1A";
pub const MAGIC_END: [u8; 8] = *b"SPLUGEND";
pub const VERSION_MAJOR: u32 = 1;
pub const VERSION_MINOR: u32 = 0;
pub const HEADER_BYTES: u32 = 256;
pub const FOOTER_BYTES: usize = 64;
pub const ENDIAN_TAG: u32 = 0x0102_0304;
pub const SECTION_ENTRY_BYTES: u32 = 64;
pub const TENSOR_DESC_BYTES: u32 = 128;

pub const ALIGN_TILE: u64 = 128;
pub const ALIGN_TENSOR: u64 = 4096;
pub const ALIGN_SECTION: u64 = 2 * 1024 * 1024;

/// The longest index region that a reader takes and a converter writes. It is read, and hashed, before anything
/// in it can be trusted. The reference artifact's has 37 MB, nearly all of them the tokenizer.
pub const MAX_INDEX_BYTES: u64 = 1 << 30;

pub const FLAG_HAS_MTP: u64 = 1;
pub const FLAG_HAS_Q2_SCREEN: u64 = 2;
pub const FLAG_HAS_TOKTAB: u64 = 4;
pub const FLAG_REPRODUCIBLE: u64 = 8;
pub const FLAG_HAS_VISION: u64 = 16;

pub const CHECKSUM_CRC32C: u32 = 1;
pub const CHECKSUM_BLAKE3: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FileHeader {
    pub version_major: u32,
    pub version_minor: u32,
    pub file_bytes: u64,
    pub flags: u64,
    pub arch_id: u32,
    pub recipe_id: u32,
    pub section_table_offset: u64,
    pub section_count: u32,
    pub tensor_table_offset: u64,
    pub tensor_count: u32,
    pub string_table_offset: u64,
    pub string_table_bytes: u64,
    pub payload_offset: u64,
    pub index_used_bytes: u64,
    pub align_tile: u32,
    pub align_tensor: u32,
    pub align_section: u32,
    pub checksum_kind: u32,
    pub index_blake3: [u8; 32],
    pub payload_blake3: [u8; 32],
    pub uuid: [u8; 16],
    pub created_unix_s: u64,
    pub footer_offset: u64,
    /// As stored; recomputed by `encode`.
    pub header_crc32c: u32,
}

pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

impl FileHeader {
    /// Serialises to 256 bytes, computing `header_crc32c`.
    pub fn encode(&self) -> [u8; 256] {
        let mut b = [0u8; 256];
        b[0..8].copy_from_slice(&MAGIC);
        let mut put32 = |o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put32(8, self.version_major);
        put32(12, self.version_minor);
        put32(16, HEADER_BYTES);
        put32(20, ENDIAN_TAG);
        put32(40, self.arch_id);
        put32(44, self.recipe_id);
        put32(56, self.section_count);
        put32(60, SECTION_ENTRY_BYTES);
        put32(72, self.tensor_count);
        put32(76, TENSOR_DESC_BYTES);
        put32(112, self.align_tile);
        put32(116, self.align_tensor);
        put32(120, self.align_section);
        put32(124, self.checksum_kind);
        let mut put64 = |o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        put64(24, self.file_bytes);
        put64(32, self.flags);
        put64(48, self.section_table_offset);
        put64(64, self.tensor_table_offset);
        put64(80, self.string_table_offset);
        put64(88, self.string_table_bytes);
        put64(96, self.payload_offset);
        put64(104, self.index_used_bytes);
        put64(208, self.created_unix_s);
        put64(216, self.footer_offset);
        b[128..160].copy_from_slice(&self.index_blake3);
        b[160..192].copy_from_slice(&self.payload_blake3);
        b[192..208].copy_from_slice(&self.uuid);
        let crc = crc32c(&b[..252]);
        b[252..256].copy_from_slice(&crc.to_le_bytes());
        b
    }

    /// Parses and checks magic, endianness, header size, version and CRC (checklist rule 1).
    pub fn decode(b: &[u8]) -> Result<FileHeader, FormatError> {
        if b.len() < 256 {
            return Err(FormatError::Truncated("header".into()));
        }
        if b[0..8] != MAGIC {
            return Err(FormatError::BadMagic);
        }
        if u32_at(b, 20) != ENDIAN_TAG {
            return Err(FormatError::Invalid("endian tag".into()));
        }
        let version_major = u32_at(b, 8);
        if version_major != VERSION_MAJOR {
            return Err(FormatError::Version(version_major));
        }
        if u32_at(b, 16) != HEADER_BYTES || u32_at(b, 60) != SECTION_ENTRY_BYTES || u32_at(b, 76) != TENSOR_DESC_BYTES {
            return Err(FormatError::Invalid("record sizes".into()));
        }
        let stored = u32_at(b, 252);
        if crc32c(&b[..252]) != stored {
            return Err(FormatError::Checksum("header_crc32c".into()));
        }
        if b[224..252].iter().any(|&x| x != 0) {
            return Err(FormatError::Invalid("non-zero reserved header bytes".into()));
        }
        Ok(FileHeader {
            version_major,
            version_minor: u32_at(b, 12),
            file_bytes: u64_at(b, 24),
            flags: u64_at(b, 32),
            arch_id: u32_at(b, 40),
            recipe_id: u32_at(b, 44),
            section_table_offset: u64_at(b, 48),
            section_count: u32_at(b, 56),
            tensor_table_offset: u64_at(b, 64),
            tensor_count: u32_at(b, 72),
            string_table_offset: u64_at(b, 80),
            string_table_bytes: u64_at(b, 88),
            payload_offset: u64_at(b, 96),
            index_used_bytes: u64_at(b, 104),
            align_tile: u32_at(b, 112),
            align_tensor: u32_at(b, 116),
            align_section: u32_at(b, 120),
            checksum_kind: u32_at(b, 124),
            index_blake3: b[128..160].try_into().unwrap(),
            payload_blake3: b[160..192].try_into().unwrap(),
            uuid: b[192..208].try_into().unwrap(),
            created_unix_s: u64_at(b, 208),
            footer_offset: u64_at(b, 216),
            header_crc32c: stored,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileFooter {
    pub file_bytes: u64,
    pub header_crc32c: u32,
    pub payload_blake3: [u8; 32],
}

impl FileFooter {
    pub fn encode(&self) -> [u8; FOOTER_BYTES] {
        let mut b = [0u8; FOOTER_BYTES];
        b[0..8].copy_from_slice(&MAGIC_END);
        b[8..16].copy_from_slice(&self.file_bytes.to_le_bytes());
        b[16..20].copy_from_slice(&self.header_crc32c.to_le_bytes());
        let crc = crc32c(&b[..20]);
        b[20..24].copy_from_slice(&crc.to_le_bytes());
        b[24..56].copy_from_slice(&self.payload_blake3);
        b
    }

    pub fn decode(b: &[u8]) -> Result<FileFooter, FormatError> {
        if b.len() < FOOTER_BYTES {
            return Err(FormatError::Truncated("footer".into()));
        }
        if b[0..8] != MAGIC_END {
            return Err(FormatError::Invalid("footer magic".into()));
        }
        if crc32c(&b[..20]) != u32_at(b, 20) {
            return Err(FormatError::Checksum("footer_crc32c".into()));
        }
        // The CRC does not cover them, and no padding begins before the record ends.
        if b[56..FOOTER_BYTES].iter().any(|&x| x != 0) {
            return Err(FormatError::Invalid("non-zero reserved footer bytes".into()));
        }
        Ok(FileFooter { file_bytes: u64_at(b, 8), header_crc32c: u32_at(b, 16), payload_blake3: b[24..56].try_into().unwrap() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_layout_is_byte_exact() {
        let h = FileHeader {
            version_major: 1,
            file_bytes: 31_794_925_568,
            arch_id: 1,
            recipe_id: 1,
            section_table_offset: 4096,
            align_tile: 128,
            align_tensor: 4096,
            align_section: 2 << 20,
            checksum_kind: 3,
            ..Default::default()
        };
        let b = h.encode();
        assert_eq!(&b[0..8], &[0x53, 0x50, 0x4C, 0x55, 0x47, 0x0D, 0x0A, 0x1A]);
        assert_eq!(&b[20..24], &[0x04, 0x03, 0x02, 0x01], "endian tag reads 04 03 02 01 on disk");
        assert_eq!(u64::from_le_bytes(b[24..32].try_into().unwrap()), 31_794_925_568);
        assert_eq!(u32::from_le_bytes(b[120..124].try_into().unwrap()), 2_097_152);
        let d = FileHeader::decode(&b).unwrap();
        assert_eq!(d.encode(), b);
        let mut bad = b;
        bad[30] ^= 1;
        assert!(matches!(FileHeader::decode(&bad), Err(FormatError::Checksum(_))));
    }

    #[test]
    fn footer_round_trips() {
        let f = FileFooter { file_bytes: 42, header_crc32c: 7, payload_blake3: [9; 32] };
        let b = f.encode();
        assert_eq!(&b[0..8], b"SPLUGEND");
        assert_eq!(FileFooter::decode(&b).unwrap(), f);
        for at in 56..FOOTER_BYTES {
            let mut b = b;
            b[at] = 1;
            assert_eq!(FileFooter::decode(&b), Err(FormatError::Invalid("non-zero reserved footer bytes".into())), "byte {at}");
        }
    }
}

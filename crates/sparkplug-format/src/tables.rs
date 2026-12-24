//! `SectionEntry` (64 B) and `TensorDesc` (128 B) records — WEIGHT_FORMAT.md §3.2, §3.3.
use sparkplug_core::weights::TensorDesc;

use crate::FormatError;

/// Section kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SectionKind {
    MetaParams = 1,
    MetaTokenizerJson = 2,
    MetaTokTab = 3,
    MetaProvenance = 4,
    Trunk = 16,
    Head = 17,
    Mtp = 18,
    Embed = 19,
    Experts = 20,
    /// The n-gram table of a Qwen4 MoE model. A token reads a few of its rows: no residency tier
    /// makes it resident, and it is read from the mapping.
    Ngram = 21,
    /// The weights of the image encoder, for a server that takes pictures. No other reads them.
    Vision = 22,
}

impl SectionKind {
    pub fn from_u32(v: u32) -> Option<SectionKind> {
        use SectionKind::*;
        [MetaParams, MetaTokenizerJson, MetaTokTab, MetaProvenance, Trunk, Head, Mtp, Embed, Experts, Ngram, Vision].into_iter().find(|k| *k as u32 == v)
    }
    pub fn is_meta(self) -> bool {
        (self as u32) < 16
    }
    pub fn name(self) -> &'static str {
        use SectionKind::*;
        match self {
            MetaParams => "META_PARAMS",
            MetaTokenizerJson => "META_TOKENIZER_JSON",
            MetaTokTab => "META_TOKTAB",
            MetaProvenance => "META_PROVENANCE",
            Trunk => "TRUNK",
            Head => "HEAD",
            Mtp => "MTP",
            Embed => "EMBED",
            Experts => "EXPERTS",
            Ngram => "NGRAM",
            Vision => "VISION",
        }
    }
}

pub const SECTION_HOT: u32 = 1;
pub const SECTION_OPTIONAL: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionEntry {
    pub kind: u32,
    pub index: u32,
    pub offset: u64,
    pub bytes: u64,
    pub crc32c: u32,
    pub flags: u32,
    pub blake3: [u8; 32],
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

impl SectionEntry {
    pub fn kind(&self) -> Option<SectionKind> {
        SectionKind::from_u32(self.kind)
    }

    pub fn encode(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.kind.to_le_bytes());
        b[4..8].copy_from_slice(&self.index.to_le_bytes());
        b[8..16].copy_from_slice(&self.offset.to_le_bytes());
        b[16..24].copy_from_slice(&self.bytes.to_le_bytes());
        b[24..28].copy_from_slice(&self.crc32c.to_le_bytes());
        b[28..32].copy_from_slice(&self.flags.to_le_bytes());
        b[32..64].copy_from_slice(&self.blake3);
        b
    }

    pub fn decode(b: &[u8]) -> SectionEntry {
        SectionEntry {
            kind: u32_at(b, 0),
            index: u32_at(b, 4),
            offset: u64_at(b, 8),
            bytes: u64_at(b, 16),
            crc32c: u32_at(b, 24),
            flags: u32_at(b, 28),
            blake3: b[32..64].try_into().unwrap(),
        }
    }
}

/// Encodes a tensor descriptor; `name_off` is its offset in the string table.
pub fn encode_tensor(t: &TensorDesc, name_off: u32) -> [u8; 128] {
    let mut b = [0u8; 128];
    b[0..4].copy_from_slice(&name_off.to_le_bytes());
    b[4..6].copy_from_slice(&(t.name.len() as u16).to_le_bytes());
    b[6..8].copy_from_slice(&t.role.to_le_bytes());
    b[8..10].copy_from_slice(&t.layer.to_le_bytes());
    b[10..12].copy_from_slice(&t.format.to_le_bytes());
    b[12..14].copy_from_slice(&t.section_index.to_le_bytes());
    b[14..16].copy_from_slice(&t.rank.to_le_bytes());
    b[16..24].copy_from_slice(&t.offset.to_le_bytes());
    b[24..32].copy_from_slice(&t.bytes.to_le_bytes());
    for (i, s) in t.shape.iter().enumerate() {
        b[32 + 4 * i..36 + 4 * i].copy_from_slice(&s.to_le_bytes());
    }
    b[48..52].copy_from_slice(&t.group.to_le_bytes());
    b[52..56].copy_from_slice(&t.tile_rows.to_le_bytes());
    b[56..64].copy_from_slice(&t.stride_bytes.to_le_bytes());
    for (i, s) in t.sub_offsets.iter().enumerate() {
        b[64 + 8 * i..72 + 8 * i].copy_from_slice(&s.to_le_bytes());
    }
    b[96..104].copy_from_slice(&t.aux.to_le_bytes());
    b[104..108].copy_from_slice(&t.crc32c.to_le_bytes());
    b[108..112].copy_from_slice(&t.flags.to_le_bytes());
    b
}

/// Decodes a tensor descriptor, resolving its name in `strings`.
pub fn decode_tensor(b: &[u8], strings: &[u8]) -> Result<TensorDesc, FormatError> {
    let name_off = u32_at(b, 0) as usize;
    let name_len = u16_at(b, 4) as usize;
    if name_off + name_len >= strings.len() || strings[name_off + name_len] != 0 {
        return Err(FormatError::Invalid("tensor name outside the string table".into()));
    }
    let name = std::str::from_utf8(&strings[name_off..name_off + name_len]).map_err(|_| FormatError::Invalid("tensor name is not UTF-8".into()))?;
    if b[112..128].iter().any(|&x| x != 0) {
        return Err(FormatError::Invalid(format!("{name}: non-zero reserved bytes")));
    }
    let rank = u16_at(b, 14);
    if rank > 4 {
        return Err(FormatError::Invalid(format!("{name}: rank {rank} > 4")));
    }
    Ok(TensorDesc {
        name: name.to_string(),
        role: u16_at(b, 6),
        layer: u16_at(b, 8),
        format: u16_at(b, 10),
        section_index: u16_at(b, 12),
        rank,
        offset: u64_at(b, 16),
        bytes: u64_at(b, 24),
        shape: [u32_at(b, 32), u32_at(b, 36), u32_at(b, 40), u32_at(b, 44)],
        group: u32_at(b, 48),
        tile_rows: u32_at(b, 52),
        stride_bytes: u64_at(b, 56),
        sub_offsets: [u64_at(b, 64), u64_at(b, 72), u64_at(b, 80), u64_at(b, 88)],
        aux: u64_at(b, 96),
        crc32c: u32_at(b, 104),
        flags: u32_at(b, 108),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_desc_round_trips_at_documented_offsets() {
        let t = TensorDesc {
            name: "blk.3.dsa.qkv_proj".into(),
            role: 0x30,
            layer: 3,
            format: 17,
            section_index: 4,
            rank: 2,
            offset: 37_748_736,
            bytes: 14_598_144,
            shape: [4608, 3072, 0, 0],
            group: 32,
            tile_rows: 16,
            stride_bytes: 50_688,
            sub_offsets: [0, 49_152, 0, 0],
            aux: 0,
            crc32c: 0xDEAD_BEEF,
            flags: 1,
        };
        let mut strings = b"head.lm\0".to_vec();
        let off = strings.len() as u32;
        strings.extend_from_slice(t.name.as_bytes());
        strings.push(0);
        let b = encode_tensor(&t, off);
        assert_eq!(u16::from_le_bytes([b[6], b[7]]), 0x30);
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 37_748_736);
        assert_eq!(u32::from_le_bytes(b[104..108].try_into().unwrap()), 0xDEAD_BEEF);
        assert_eq!(decode_tensor(&b, &strings).unwrap(), t);
        assert!(decode_tensor(&b, &strings[..strings.len() - 1]).is_err());
    }

    #[test]
    fn section_entry_round_trips() {
        let s = SectionEntry { kind: 20, index: 36, offset: 6_427_770_880, bytes: 905_969_664, crc32c: 0, flags: 0, blake3: [3; 32] };
        assert_eq!(SectionEntry::decode(&s.encode()), s);
        assert_eq!(s.kind(), Some(SectionKind::Experts));
    }
}

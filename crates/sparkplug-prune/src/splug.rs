//! The routed-expert tensors of a `.splug` artifact (docs/WEIGHT_FORMAT.md §3.1, §3.3, §6.5,
//! §6.6), found by reading the header and the tensor table. Just enough of the format to locate
//! expert records: this crate depends on the format crate only in its tests, where
//! `tests/conformance.rs` holds this reader against it.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::error::{PruneError, Result};
use crate::payload::{FfnGeom, PayloadKind, RecordLayout};
use crate::source::{ExpertSource, Parts, SourceLayer};

pub const MAGIC: [u8; 8] = *b"SPLUG\r\n\x1A";
const HEADER_BYTES: usize = 256;
const TENSOR_DESC_BYTES: usize = 128;
const ENDIAN_TAG: u32 = 0x0102_0304;
/// `TensorRole::MoeExperts`: the `[experts, hidden, latent]` records of one latent MoE.
pub const ROLE_MOE_EXPERTS: u16 = 0x0057;
/// A table larger than this is not a `.splug` index.
const MAX_TABLE_BYTES: u64 = 1 << 30;

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The expert tensors of an artifact.
#[derive(Debug)]
pub struct SplugSource {
    path: PathBuf,
    file: File,
    layers: Vec<SourceLayer>,
    /// `(offset of the tensor, bytes per expert)` per layer.
    tensors: Vec<(u64, u64)>,
    uuid: [u8; 16],
    /// Expert tensors in a format this crate does not prune, with the reason.
    skipped: Vec<(String, String)>,
}

impl SplugSource {
    pub fn open(path: &Path) -> Result<SplugSource> {
        let io = |e| PruneError::io(path.display(), e);
        let file = File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        let mut h = [0u8; HEADER_BYTES];
        if len < HEADER_BYTES as u64 || file.read_exact_at(&mut h, 0).is_err() {
            return Err(PruneError::Truncated(format!("{} is shorter than a .splug header", path.display())));
        }
        if h[0..8] != MAGIC {
            return Err(PruneError::BadMagic(format!("{} is not a .splug artifact", path.display())));
        }
        if u32_at(&h, 20) != ENDIAN_TAG {
            return Err(PruneError::invalid("endian tag"));
        }
        if u32_at(&h, 8) != 1 {
            return Err(PruneError::Version(u32_at(&h, 8)));
        }
        if u32_at(&h, 16) != HEADER_BYTES as u32 || u32_at(&h, 76) != TENSOR_DESC_BYTES as u32 {
            return Err(PruneError::invalid("header or tensor descriptor size"));
        }
        if crc32c::crc32c(&h[..252]) != u32_at(&h, 252) {
            return Err(PruneError::Checksum("header_crc32c".into()));
        }
        if u64_at(&h, 24) != len {
            return Err(PruneError::Truncated(format!("the header says {} bytes, the file has {len}", u64_at(&h, 24))));
        }
        let table = |offset: u64, bytes: u64, what: &str| -> Result<Vec<u8>> {
            if bytes > MAX_TABLE_BYTES || offset.checked_add(bytes).is_none_or(|end| end > len) {
                return Err(PruneError::invalid(format!("{what} outside the file")));
            }
            let mut b = vec![0u8; bytes as usize];
            file.read_exact_at(&mut b, offset).map_err(io)?;
            Ok(b)
        };
        let descs = table(u64_at(&h, 64), u32_at(&h, 72) as u64 * TENSOR_DESC_BYTES as u64, "tensor table")?;
        let strings = table(u64_at(&h, 80), u64_at(&h, 88), "string table")?;
        let (mut found, mut skipped) = (Vec::new(), Vec::new());
        for d in descs.chunks_exact(TENSOR_DESC_BYTES) {
            if u16_at(d, 6) != ROLE_MOE_EXPERTS {
                continue;
            }
            let (name_off, name_len) = (u32_at(d, 0) as usize, u16_at(d, 4) as usize);
            let name = strings
                .get(name_off..name_off + name_len)
                .and_then(|s| std::str::from_utf8(s).ok())
                .ok_or_else(|| PruneError::invalid("tensor name outside the string table"))?
                .to_string();
            let layer_id = u16_at(d, 8) as u32;
            match SplugSource::expert_tensor(d, len) {
                Ok((kind, geom, n_experts, offset, stride)) => {
                    found.push((SourceLayer { name, layer_id, kind, geom, n_experts, aux: u64_at(d, 96) }, (offset, stride)))
                }
                Err(e) => skipped.push((name, e.to_string())),
            }
        }
        if found.is_empty() {
            let why = skipped.first().map_or(String::new(), |(n, e)| format!(" ({n}: {e})"));
            return Err(PruneError::invalid(format!("no prunable expert tensor in {}{why}", path.display())));
        }
        found.sort_by_key(|(l, _)| l.layer_id);
        if let Some(w) = found.windows(2).find(|w| w[0].0.layer_id == w[1].0.layer_id) {
            return Err(PruneError::invalid(format!("{} and {} both hold the experts of layer {}", w[0].0.name, w[1].0.name, w[0].0.layer_id)));
        }
        let (layers, tensors) = found.into_iter().unzip();
        Ok(SplugSource { path: path.to_path_buf(), file, layers, tensors, uuid: h[192..208].try_into().unwrap(), skipped })
    }

    /// Checks one `MoeExperts` descriptor against the record layout of its format.
    fn expert_tensor(d: &[u8], file_len: u64) -> Result<(PayloadKind, FfnGeom, u32, u64, u64)> {
        let format = u16_at(d, 10);
        let kind = match PayloadKind::from_u32(format as u32) {
            Some(k @ (PayloadKind::W25Q2 | PayloadKind::Mxfp4)) => k,
            _ => return Err(PruneError::unsupported(format!("expert records in tensor format {format}"))),
        };
        if u16_at(d, 14) != 3 {
            return Err(PruneError::invalid("an expert tensor is [experts, hidden, latent]"));
        }
        let (n_experts, hidden, latent) = (u32_at(d, 32), u32_at(d, 36) as usize, u32_at(d, 40) as usize);
        let geom = FfnGeom::new(hidden, latent, latent);
        let layout = RecordLayout::dense(kind, geom)?;
        let (offset, bytes, stride) = (u64_at(d, 16), u64_at(d, 24), u64_at(d, 56));
        let planes = [layout.up.codes.offset, layout.up.scales.map_or(0, |s| s.offset), layout.down.codes.offset, layout.down.scales.map_or(0, |s| s.offset)];
        if stride != layout.bytes as u64 || (0..4).any(|i| u64_at(d, 64 + 8 * i) != planes[i] as u64) {
            return Err(PruneError::invalid(format!("record stride or plane offsets differ from the {kind} record of {geom:?}")));
        }
        if n_experts == 0
            || (n_experts as u64).checked_mul(stride).is_none_or(|need| need > bytes)
            || offset.checked_add(bytes).is_none_or(|end| end > file_len)
        {
            return Err(PruneError::invalid("expert tensor outside the file"));
        }
        Ok((kind, geom, n_experts, offset, stride))
    }

    pub fn skipped(&self) -> &[(String, String)] {
        &self.skipped
    }
}

impl ExpertSource for SplugSource {
    fn describe(&self) -> String {
        let experts: u64 = self.layers.iter().map(|l| l.n_experts as u64).sum();
        format!(".splug artifact {} ({} expert tensors, {experts} experts)", self.path.display(), self.layers.len())
    }

    fn layers(&self) -> &[SourceLayer] {
        &self.layers
    }

    fn read(&self, layer: usize, expert: u32, parts: Parts, record: &mut Vec<u8>) -> Result<()> {
        let (l, &(offset, stride)) = self.layers.get(layer).zip(self.tensors.get(layer)).ok_or_else(|| PruneError::invalid(format!("layer index {layer}")))?;
        if expert >= l.n_experts {
            return Err(PruneError::invalid(format!("expert {expert} of {}", l.name)));
        }
        let layout = RecordLayout::dense(l.kind, l.geom)?;
        record.clear();
        record.resize(layout.bytes, 0);
        // `[W1 codes | S1 | W2 codes | S2]`: the down projection is the tail of the record.
        let from = if parts == Parts::Down { layout.down.codes.offset } else { 0 };
        self.file.read_exact_at(&mut record[from..], offset + expert as u64 * stride + from as u64).map_err(|e| PruneError::io(self.path.display(), e))
    }

    fn source_id(&self) -> [u8; 16] {
        self.uuid
    }

    fn files(&self) -> Vec<PathBuf> {
        vec![self.path.clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `MoeExperts` descriptor of `n_experts` records of `kind` and `geom`, as the converter
    /// writes it (docs/WEIGHT_FORMAT.md §3.3).
    fn desc(kind: PayloadKind, geom: FfnGeom, n_experts: u32, offset: u64, bytes: u64) -> [u8; TENSOR_DESC_BYTES] {
        let layout = RecordLayout::dense(kind, geom).unwrap();
        let mut d = [0u8; TENSOR_DESC_BYTES];
        d[6..8].copy_from_slice(&ROLE_MOE_EXPERTS.to_le_bytes());
        d[10..12].copy_from_slice(&(kind as u32 as u16).to_le_bytes());
        d[14..16].copy_from_slice(&3u16.to_le_bytes());
        d[16..24].copy_from_slice(&offset.to_le_bytes());
        d[24..32].copy_from_slice(&bytes.to_le_bytes());
        d[32..36].copy_from_slice(&n_experts.to_le_bytes());
        d[36..40].copy_from_slice(&(geom.hidden as u32).to_le_bytes());
        d[40..44].copy_from_slice(&(geom.d_in as u32).to_le_bytes());
        d[56..64].copy_from_slice(&(layout.bytes as u64).to_le_bytes());
        let planes = [layout.up.codes.offset, layout.up.scales.unwrap().offset, layout.down.codes.offset, layout.down.scales.unwrap().offset];
        for (i, p) in planes.iter().enumerate() {
            d[64 + 8 * i..72 + 8 * i].copy_from_slice(&(*p as u64).to_le_bytes());
        }
        d
    }

    /// A minimal artifact: the header fields this reader looks at, the tensor table, the string
    /// table and zeroed records, one `(name, layer, kind, geom, experts)` per tensor.
    fn artifact(tensors: &[(&str, u16, PayloadKind, FfnGeom, u32)]) -> Vec<u8> {
        let table_at = HEADER_BYTES;
        let strings_at = table_at + tensors.len() * TENSOR_DESC_BYTES;
        let strings: Vec<u8> = tensors.iter().flat_map(|t| t.0.bytes()).collect();
        let (mut name_at, mut data_at) = (0usize, strings_at + strings.len());
        let mut descs = Vec::new();
        for &(name, layer, kind, geom, n) in tensors {
            let bytes = n as usize * RecordLayout::dense(kind, geom).unwrap().bytes;
            let mut d = desc(kind, geom, n, data_at as u64, bytes as u64);
            d[0..4].copy_from_slice(&(name_at as u32).to_le_bytes());
            d[4..6].copy_from_slice(&(name.len() as u16).to_le_bytes());
            d[8..10].copy_from_slice(&layer.to_le_bytes());
            descs.extend_from_slice(&d);
            (name_at, data_at) = (name_at + name.len(), data_at + bytes);
        }
        let mut h = [0u8; HEADER_BYTES];
        h[0..8].copy_from_slice(&MAGIC);
        for (at, v) in [(8, 1), (16, HEADER_BYTES as u32), (20, ENDIAN_TAG), (72, tensors.len() as u32), (76, TENSOR_DESC_BYTES as u32)] {
            h[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (at, v) in [(24, data_at), (64, table_at), (80, strings_at), (88, strings.len())] {
            h[at..at + 8].copy_from_slice(&(v as u64).to_le_bytes());
        }
        h[192..208].copy_from_slice(&[0xA5; 16]);
        let crc = crc32c::crc32c(&h[..252]);
        h[252..256].copy_from_slice(&crc.to_le_bytes());
        let mut file = [&h[..], &descs, &strings].concat();
        file.resize(data_at, 0);
        file
    }

    #[test]
    fn an_artifact_is_opened_by_its_tables_and_two_tensors_of_one_layer_are_refused() {
        let dir = std::env::temp_dir().join(format!("sparkplug-prune-splug-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let open = |bytes: &[u8]| {
            let path = dir.join("a.splug");
            std::fs::write(&path, bytes).unwrap();
            SplugSource::open(&path)
        };
        let (w25, mx) = (FfnGeom::new(128, 64, 64), FfnGeom::new(64, 32, 32));
        let good = artifact(&[("mtp.experts", 40, PayloadKind::Mxfp4, mx, 3), ("blocks.7.experts", 7, PayloadKind::W25Q2, w25, 2)]);
        let src = open(&good).unwrap();
        let seen: Vec<_> = src.layers().iter().map(|l| (l.layer_id, l.name.as_str(), l.kind, l.geom, l.n_experts)).collect();
        assert_eq!(seen, vec![(7, "blocks.7.experts", PayloadKind::W25Q2, w25, 2), (40, "mtp.experts", PayloadKind::Mxfp4, mx, 3)], "in layer order");
        assert_eq!((src.source_id(), src.files()), ([0xA5; 16], vec![dir.join("a.splug")]));
        let mut record = vec![1u8; 7];
        src.read(1, 2, Parts::All, &mut record).unwrap();
        assert!(record.len() == RecordLayout::dense(PayloadKind::Mxfp4, mx).unwrap().bytes && record.iter().all(|&b| b == 0));
        assert!(src.read(1, 3, Parts::All, &mut record).is_err() && src.read(2, 0, Parts::Down, &mut record).is_err());

        // A source is addressed by layer id: two expert tensors of one layer are not guessed at.
        let twice = artifact(&[("a.experts", 7, PayloadKind::W25Q2, w25, 2), ("b.experts", 7, PayloadKind::Mxfp4, mx, 1)]);
        assert!(open(&twice).unwrap_err().to_string().contains("a.experts and b.experts both hold the experts of layer 7"));

        // Shorter than its header says, a name outside the string table, a damaged header.
        assert!(matches!(open(&good[..good.len() - 1]), Err(PruneError::Truncated(_))));
        let mut far = good.clone();
        far[HEADER_BYTES + 4..HEADER_BYTES + 6].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(open(&far).unwrap_err().to_string().contains("outside the string table"));
        let mut flipped = good.clone();
        flipped[72] ^= 1;
        assert!(matches!(open(&flipped), Err(PruneError::Checksum(_))));
        assert!(matches!(open(&good[..100]), Err(PruneError::Truncated(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_descriptor_is_held_to_the_record_layout_and_to_the_file() {
        let geom = FfnGeom::NEMOCHONK_EXPERT;
        for (kind, record) in [(PayloadKind::W25Q2, 1_769_472u64), (PayloadKind::Mxfp4, 3_342_336)] {
            let d = desc(kind, geom, 512, 4096, 512 * record);
            assert_eq!(SplugSource::expert_tensor(&d, 4096 + 512 * record).unwrap(), (kind, geom, 512, 4096, record));
            assert!(SplugSource::expert_tensor(&d, 4095 + 512 * record).is_err(), "{kind}: the tensor ends beyond the file");
            assert!(SplugSource::expert_tensor(&desc(kind, geom, 513, 4096, 512 * record), u64::MAX).is_err(), "{kind}: more experts than bytes");
            assert!(SplugSource::expert_tensor(&desc(kind, geom, 0, 4096, 512 * record), u64::MAX).is_err(), "{kind}: no expert");
            let mut other = d;
            other[56] ^= 0x80;
            assert!(SplugSource::expert_tensor(&other, u64::MAX).is_err(), "{kind}: another stride");
            let mut other = d;
            other[64 + 8] ^= 0x80;
            assert!(SplugSource::expert_tensor(&other, u64::MAX).is_err(), "{kind}: another plane offset");
            let mut other = d;
            other[10] = 16;
            assert!(SplugSource::expert_tensor(&other, u64::MAX).is_err(), "{kind}: a format without expert records");
        }
    }

    #[test]
    fn an_expert_count_whose_bytes_would_wrap_is_refused() {
        // 2^32 − 1 records of 2^39 bytes: the product does not fit 64 bits. It must be refused,
        // not wrapped into something that fits the tensor.
        let geom = FfnGeom::new(1 << 24, 1 << 16, 1 << 16);
        let record = RecordLayout::dense(PayloadKind::W25Q2, geom).unwrap().bytes as u64;
        assert!(record > 1 << 39 && (u32::MAX as u64).checked_mul(record).is_none());
        let wrapped = (u32::MAX as u64).wrapping_mul(record);
        let d = desc(PayloadKind::W25Q2, geom, u32::MAX, 4096, wrapped);
        assert!(SplugSource::expert_tensor(&d, u64::MAX).is_err());
    }
}

//! CHW25V01 import (§6.5): parse and validate the container, then copy expert records verbatim.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::{ExpertGeom, W25_SIGN_MASK};
use sparkplug_core::numerics::f16_to_f32;

use crate::FormatError;

pub const MAGIC: [u8; 8] = *b"CHW25V01";
pub const HEADER_BYTES: u64 = 64;
pub const ENTRY_BYTES: u64 = 64;

/// The 64-byte header, struct `<8s6IQf5I`.
#[derive(Debug, Clone, PartialEq)]
pub struct W25Header {
    pub version: u32,
    pub num_layers: u32,
    pub num_experts: u32,
    pub n_mid: u32,
    pub k_lat: u32,
    pub group_size: u32,
    pub sign_mask: u64,
    pub avg_bpw: f32,
}

/// One 64-byte directory entry, struct `<iIQQIIff6I`.
#[derive(Debug, Clone, PartialEq)]
pub struct W25Entry {
    pub ckpt_layer_idx: i32,
    pub num_experts: u32,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub w1_q3_count: u32,
    pub w2_q3_count: u32,
    pub w1_mean_cos: f32,
    pub w2_mean_cos: f32,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl W25Header {
    pub fn decode(b: &[u8]) -> Result<W25Header, FormatError> {
        if b.len() < 64 || b[0..8] != MAGIC {
            return Err(FormatError::Inventory("W25 file: bad magic (expected CHW25V01)".into()));
        }
        Ok(W25Header {
            version: u32_at(b, 8),
            num_layers: u32_at(b, 12),
            num_experts: u32_at(b, 16),
            n_mid: u32_at(b, 20),
            k_lat: u32_at(b, 24),
            group_size: u32_at(b, 28),
            sign_mask: u64_at(b, 32),
            avg_bpw: f32_at(b, 40),
        })
    }

    pub fn encode(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&MAGIC);
        for (i, v) in [self.version, self.num_layers, self.num_experts, self.n_mid, self.k_lat, self.group_size].iter().enumerate() {
            b[8 + 4 * i..12 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        b[32..40].copy_from_slice(&self.sign_mask.to_le_bytes());
        b[40..44].copy_from_slice(&self.avg_bpw.to_le_bytes());
        b
    }

    pub fn geom(&self) -> ExpertGeom {
        ExpertGeom { n_mid: self.n_mid as usize, k_lat: self.k_lat as usize }
    }

    /// Bytes of one expert record (`[W1 codes | S1 | W2 codes | S2]`).
    pub fn record_bytes(&self) -> u64 {
        self.geom().w25_sub_offsets().1
    }

    /// Bytes of the per-layer bit-width table (one byte per expert and matrix).
    pub fn table_bytes(&self) -> u64 {
        2 * self.num_experts as u64
    }
}

impl W25Entry {
    pub fn decode(b: &[u8]) -> W25Entry {
        W25Entry {
            ckpt_layer_idx: u32_at(b, 0) as i32,
            num_experts: u32_at(b, 4),
            data_offset: u64_at(b, 8),
            data_bytes: u64_at(b, 16),
            w1_q3_count: u32_at(b, 24),
            w2_q3_count: u32_at(b, 28),
            w1_mean_cos: f32_at(b, 32),
            w2_mean_cos: f32_at(b, 36),
        }
    }

    pub fn encode(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.ckpt_layer_idx.to_le_bytes());
        b[4..8].copy_from_slice(&self.num_experts.to_le_bytes());
        b[8..16].copy_from_slice(&self.data_offset.to_le_bytes());
        b[16..24].copy_from_slice(&self.data_bytes.to_le_bytes());
        b[24..28].copy_from_slice(&self.w1_q3_count.to_le_bytes());
        b[28..32].copy_from_slice(&self.w2_q3_count.to_le_bytes());
        b[32..36].copy_from_slice(&self.w1_mean_cos.to_le_bytes());
        b[36..40].copy_from_slice(&self.w2_mean_cos.to_le_bytes());
        b
    }
}

/// What the architecture expects of the W25 file.
#[derive(Debug, Clone)]
pub struct W25Expect {
    pub num_experts: u32,
    pub n_mid: u32,
    pub k_lat: u32,
    /// Checkpoint sublayer index of each latent MoE, in block order.
    pub layers: Vec<u32>,
}

/// An open CHW25V01 file: header and directory parsed, payload read on demand.
#[derive(Debug)]
pub struct W25File {
    pub path: PathBuf,
    file: File,
    pub file_bytes: u64,
    pub header: W25Header,
    pub entries: Vec<W25Entry>,
}

impl W25File {
    /// Reads the header and the directory (`64 + 64·L` bytes).
    pub fn open(path: &Path) -> Result<W25File, FormatError> {
        let file = File::open(path).map_err(|e| FormatError::io(path.display(), e))?;
        let file_bytes = file.metadata().map_err(|e| FormatError::io(path.display(), e))?.len();
        // A file that ends before its header or its directory does is no W25 file. Read all the same, its end
        // would come back as a failure to read it.
        let short = |what: &str, takes: u64| FormatError::Inventory(format!("W25 file {}: {file_bytes} bytes, and {what} takes {takes}", path.display()));
        if file_bytes < HEADER_BYTES {
            return Err(short("its header", HEADER_BYTES));
        }
        let mut hb = [0u8; 64];
        file.read_exact_at(&mut hb, 0).map_err(|e| FormatError::io(path.display(), e))?;
        let header = W25Header::decode(&hb)?;
        if header.num_layers > 4096 {
            return Err(FormatError::Inventory(format!("W25 file: implausible layer count {}", header.num_layers)));
        }
        let directory_end = HEADER_BYTES + header.num_layers as u64 * ENTRY_BYTES;
        if file_bytes < directory_end {
            return Err(short(&format!("the directory of its {} layers", header.num_layers), directory_end));
        }
        let mut dir = vec![0u8; (header.num_layers as u64 * ENTRY_BYTES) as usize];
        file.read_exact_at(&mut dir, HEADER_BYTES).map_err(|e| FormatError::io(path.display(), e))?;
        let entries = dir.chunks(64).map(W25Entry::decode).collect();
        Ok(W25File { path: path.to_path_buf(), file, file_bytes, header, entries })
    }

    /// Checks header, directory and file size against the architecture (inventory step, §8.2).
    pub fn validate(&self, want: &W25Expect) -> Result<(), FormatError> {
        let h = &self.header;
        let bad = |m: String| Err(FormatError::Inventory(format!("W25 file {}: {m}", self.path.display())));
        if h.version != 1 {
            return bad(format!("version {} ≠ 1", h.version));
        }
        if h.group_size != 64 {
            return bad(format!("group_size {} ≠ 64", h.group_size));
        }
        if h.sign_mask != W25_SIGN_MASK {
            return bad(format!("WHT64 sign mask {:#018x} ≠ {W25_SIGN_MASK:#018x}", h.sign_mask));
        }
        if (h.num_experts, h.n_mid, h.k_lat) != (want.num_experts, want.n_mid, want.k_lat) {
            return bad(format!(
                "geometry E={} n_mid={} k_lat={}, expected E={} n_mid={} k_lat={}",
                h.num_experts, h.n_mid, h.k_lat, want.num_experts, want.n_mid, want.k_lat
            ));
        }
        let got: Vec<i64> = self.entries.iter().map(|e| e.ckpt_layer_idx as i64).collect();
        let exp: Vec<i64> = want.layers.iter().map(|&l| l as i64).collect();
        if got != exp {
            return bad(format!("directory lists sublayers {got:?}, the checkpoint's latent MoEs are {exp:?}"));
        }
        let blob = h.table_bytes() + h.num_experts as u64 * h.record_bytes();
        let mut expect_off = HEADER_BYTES + ENTRY_BYTES * h.num_layers as u64;
        for (i, e) in self.entries.iter().enumerate() {
            if e.num_experts != h.num_experts || e.data_bytes != blob {
                return bad(format!("entry {i}: {} experts / {} bytes, expected {} / {blob}", e.num_experts, e.data_bytes, h.num_experts));
            }
            if e.data_offset != expect_off {
                return bad(format!("entry {i}: data_offset {} ≠ {expect_off}", e.data_offset));
            }
            if e.w1_q3_count != 0 || e.w2_q3_count != 0 {
                return bad(format!("entry {i}: 3-bit rows present (q3 counts {}, {}); only pure 2-bit is supported", e.w1_q3_count, e.w2_q3_count));
            }
            expect_off += blob;
        }
        if self.file_bytes != expect_off {
            return bad(format!("file is {} bytes, directory implies {expect_off}", self.file_bytes));
        }
        Ok(())
    }

    /// Asserts the layer's bit-width table is all 2 (§8.2 transform `W25Q2`).
    pub fn check_bitwidths(&self, layer: usize) -> Result<(), FormatError> {
        let mut t = vec![0u8; self.header.table_bytes() as usize];
        self.file.read_exact_at(&mut t, self.entries[layer].data_offset).map_err(|e| FormatError::io(self.path.display(), e))?;
        if let Some(i) = t.iter().position(|&b| b != 2) {
            return Err(FormatError::Inventory(format!("W25 layer {layer}: bit-width table entry {i} is {} (expected 2)", t[i])));
        }
        Ok(())
    }

    /// Refuses records of `layer`, from expert `first` on, with an FP16 scale that is NaN or infinite.
    pub fn check_scales(&self, layer: usize, first: u64, records: &[u8]) -> Result<(), FormatError> {
        let (so, size) = self.header.geom().w25_sub_offsets();
        for (e, r) in records.chunks_exact(size as usize).enumerate() {
            for (plane, start, end) in [("S1", so[1], so[2]), ("S2", so[3], size)] {
                let scales = r[start as usize..end as usize].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]));
                if let Some((i, bits)) = scales.enumerate().find(|(_, s)| s & 0x7C00 == 0x7C00) {
                    let name = format!("W25 layer {layer}, expert {}: {plane}", first + e as u64);
                    return Err(FormatError::Inventory(super::not_finite(&name, &[(end - start) / 2], i, f16_to_f32(bits))));
                }
            }
        }
        Ok(())
    }

    /// Reads `count` expert records of a layer starting at expert `first` into `out`.
    pub fn read_records(&self, layer: usize, first: u64, out: &mut [u8]) -> Result<(), FormatError> {
        let off = self.entries[layer].data_offset + self.header.table_bytes() + first * self.header.record_bytes();
        self.file.read_exact_at(out, off).map_err(|e| FormatError::io(self.path.display(), e))
    }
}

/// Serialises a CHW25V01 file from per-layer expert records (used by the tiny fixture).
pub fn encode_file(header: &W25Header, layers: &[(i32, Vec<u8>)]) -> Vec<u8> {
    let blob = header.table_bytes() + header.num_experts as u64 * header.record_bytes();
    let mut out = header.encode().to_vec();
    let mut off = HEADER_BYTES + ENTRY_BYTES * layers.len() as u64;
    for (idx, recs) in layers {
        assert_eq!(recs.len() as u64, blob - header.table_bytes());
        let e = W25Entry {
            ckpt_layer_idx: *idx,
            num_experts: header.num_experts,
            data_offset: off,
            data_bytes: blob,
            w1_q3_count: 0,
            w2_q3_count: 0,
            w1_mean_cos: 0.99,
            w2_mean_cos: 0.98,
        };
        out.extend_from_slice(&e.encode());
        off += blob;
    }
    for (_, recs) in layers {
        out.extend(std::iter::repeat_n(2u8, header.table_bytes() as usize));
        out.extend_from_slice(recs);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_header() -> W25Header {
        W25Header { version: 1, num_layers: 1, num_experts: 2, n_mid: 128, k_lat: 64, group_size: 64, sign_mask: W25_SIGN_MASK, avg_bpw: 2.25 }
    }

    #[test]
    fn header_struct_layout() {
        let b = tiny_header().encode();
        assert_eq!(&b[0..8], b"CHW25V01");
        assert_eq!(u32::from_le_bytes(b[20..24].try_into().unwrap()), 128, "n_mid is the 4th u32");
        assert_eq!(u64::from_le_bytes(b[32..40].try_into().unwrap()), 0x8777_7888_7888_7888);
        assert_eq!(W25Header::decode(&b).unwrap(), tiny_header());
        // Real geometry: records of 1,769,472 B (§6.5).
        let real = W25Header { n_mid: 4096, k_lat: 768, num_experts: 512, ..tiny_header() };
        assert_eq!(real.record_bytes(), 1_769_472);
        assert_eq!(real.table_bytes() + 512 * real.record_bytes(), 905_970_688);
    }

    #[test]
    fn validate_and_import_a_synthetic_file() {
        let h = tiny_header();
        let recs: Vec<u8> = (0..2 * h.record_bytes()).map(|i| (i % 251) as u8).collect();
        let bytes = encode_file(&h, &[(5, recs.clone())]);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.bin");
        std::fs::write(&p, &bytes).unwrap();
        let f = W25File::open(&p).unwrap();
        let want = W25Expect { num_experts: 2, n_mid: 128, k_lat: 64, layers: vec![5] };
        f.validate(&want).unwrap();
        f.check_bitwidths(0).unwrap();
        let mut out = vec![0u8; h.record_bytes() as usize];
        f.read_records(0, 1, &mut out).unwrap();
        assert_eq!(out, recs[h.record_bytes() as usize..]);
        // Wrong sublayer list, wrong sign mask, a 3-bit table entry: each is rejected.
        assert!(f.validate(&W25Expect { layers: vec![7], ..want.clone() }).is_err());
        let mut bad = bytes.clone();
        bad[32] ^= 1;
        std::fs::write(&p, &bad).unwrap();
        assert!(W25File::open(&p).unwrap().validate(&want).is_err());
        let mut bad = bytes.clone();
        bad[128 + 3] = 3;
        std::fs::write(&p, &bad).unwrap();
        assert!(W25File::open(&p).unwrap().check_bitwidths(0).is_err());
        std::fs::write(&p, &bytes[..bytes.len() - 1]).unwrap();
        assert!(W25File::open(&p).unwrap().validate(&want).is_err());
    }

    /// Reads only the header, the directory and 28 KiB of bit-width tables of the real file, which
    /// `SPARKPLUG_W25_BIN` names.
    #[test]
    fn real_w25_file_validates_if_present() {
        let p = PathBuf::from(std::env::var("SPARKPLUG_W25_BIN").unwrap_or_else(|_| "/path/to/moe_wht64_ldlq_225.bin".to_owned()));
        if !p.exists() {
            eprintln!("skipped: {} not present", p.display());
            return;
        }
        let f = W25File::open(&p).unwrap();
        assert_eq!(f.file_bytes, 25_367_181_120);
        assert_eq!(f.entries[0].data_offset, 1_856);
        let layers = vec![5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66];
        f.validate(&W25Expect { num_experts: 512, n_mid: 4096, k_lat: 768, layers }).unwrap();
        assert!((f.entries[0].w1_mean_cos - 0.99125).abs() < 1e-4 && (f.entries[0].w2_mean_cos - 0.97841).abs() < 1e-4);
        for i in 0..28 {
            f.check_bitwidths(i).unwrap();
        }
    }
}

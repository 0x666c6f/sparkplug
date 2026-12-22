//! SafeTensors shards: headers parsed up front (8-byte length + JSON), tensors read by `pread`.
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};

use super::dense::SourceLayout;
use crate::formats::{fp8, not_finite, raw};
use crate::FormatError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StEntry {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub shard: usize,
    /// Absolute file offset of the first data byte.
    pub start: u64,
    pub len: u64,
}

impl StEntry {
    pub fn elems(&self) -> u64 {
        self.shape.iter().product()
    }
}

#[derive(Debug)]
pub struct Shard {
    pub path: PathBuf,
    pub file: File,
    pub bytes: u64,
}

/// A checkpoint directory: `params.json`, `tekken.json` and `consolidated*.safetensors` — or, for
/// a dense model in Hugging Face's layout, `config.json`, `tekken.json` and `model*.safetensors`.
#[derive(Debug)]
pub struct Checkpoint {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub tensors: HashMap<String, StEntry>,
    /// Which of the two the shards are.
    pub layout: SourceLayout,
}

pub fn dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

fn parse_header(path: &Path, shard: usize, file: &File, out: &mut HashMap<String, StEntry>) -> Result<u64, FormatError> {
    let bytes = file.metadata().map_err(|e| FormatError::io(path.display(), e))?.len();
    let mut lb = [0u8; 8];
    file.read_exact_at(&mut lb, 0).map_err(|e| FormatError::io(path.display(), e))?;
    let n = u64::from_le_bytes(lb);
    if n > 256 << 20 || 8 + n > bytes {
        return Err(FormatError::Inventory(format!("{}: implausible SafeTensors header length {n}", path.display())));
    }
    let mut hb = vec![0u8; n as usize];
    file.read_exact_at(&mut hb, 8).map_err(|e| FormatError::io(path.display(), e))?;
    let v: serde_json::Value = serde_json::from_slice(&hb).map_err(|e| FormatError::Inventory(format!("{}: header JSON: {e}", path.display())))?;
    let obj = v.as_object().ok_or_else(|| FormatError::Inventory(format!("{}: header is not an object", path.display())))?;
    for (name, t) in obj {
        if name == "__metadata__" {
            continue;
        }
        let bad = || FormatError::Inventory(format!("{}: malformed entry {name}", path.display()));
        let dtype = t["dtype"].as_str().ok_or_else(bad)?.to_string();
        let shape: Vec<u64> = t["shape"].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().ok_or_else(bad)).collect::<Result<_, _>>()?;
        let offs = t["data_offsets"].as_array().ok_or_else(bad)?;
        let (b, e) = (offs.first().and_then(|x| x.as_u64()).ok_or_else(bad)?, offs.get(1).and_then(|x| x.as_u64()).ok_or_else(bad)?);
        let start = 8 + n + b;
        if e < b || start + (e - b) > bytes {
            return Err(FormatError::Inventory(format!("{}: {name} lies outside the file", path.display())));
        }
        if let Some(sz) = dtype_size(&dtype) {
            if shape.iter().product::<u64>() * sz != e - b {
                return Err(FormatError::Inventory(format!("{}: {name} size does not match its shape", path.display())));
            }
        }
        out.insert(name.clone(), StEntry { dtype, shape, shard, start, len: e - b });
    }
    Ok(bytes)
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint, FormatError> {
        let files: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| FormatError::io(dir.display(), e))?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        let shards_of = |prefix: &str| -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = files
                .iter()
                .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".safetensors")))
                .cloned()
                .collect();
            v.sort();
            v
        };
        // Consolidated shards win when a directory holds both layouts (as Mistral's releases do).
        let consolidated = shards_of("consolidated");
        let (names, layout) = if consolidated.is_empty() { (shards_of("model"), SourceLayout::Hf) } else { (consolidated, SourceLayout::Consolidated) };
        if names.is_empty() {
            return Err(FormatError::Inventory(format!("{}: no consolidated*.safetensors (or model*.safetensors) shards", dir.display())));
        }
        let mut tensors = HashMap::new();
        let mut shards = Vec::new();
        for (i, p) in names.into_iter().enumerate() {
            let file = File::open(&p).map_err(|e| FormatError::io(p.display(), e))?;
            let bytes = parse_header(&p, i, &file, &mut tensors)?;
            shards.push(Shard { path: p, file, bytes });
        }
        Ok(Checkpoint { dir: dir.to_path_buf(), shards, tensors, layout })
    }

    pub fn entry(&self, name: &str) -> Result<&StEntry, FormatError> {
        self.tensors.get(name).ok_or_else(|| FormatError::Inventory(format!("checkpoint has no tensor {name}")))
    }

    /// Checks a tensor's dtype and shape (inventory, §8.2 step 1).
    pub fn expect(&self, name: &str, shape: &[u64], dtype: &str) -> Result<&StEntry, FormatError> {
        let e = self.entry(name)?;
        if e.shape != shape || e.dtype != dtype {
            return Err(FormatError::Inventory(format!("{name}: expected {dtype} {shape:?}, checkpoint has {} {:?}", e.dtype, e.shape)));
        }
        Ok(e)
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let e = self.entry(name)?;
        let mut buf = vec![0u8; e.len as usize];
        let sh = &self.shards[e.shard];
        sh.file.read_exact_at(&mut buf, e.start).map_err(|err| FormatError::io(sh.path.display(), err))?;
        // Each source tensor is streamed once: keep its pages out of the page cache.
        crate::pagecache::drop_range(&sh.file, e.start, e.len);
        Ok(buf)
    }

    /// Reads rows `[r0, r0 + rows)` of a 2-D tensor.
    pub fn read_rows(&self, name: &str, r0: u64, rows: u64) -> Result<Vec<u8>, FormatError> {
        let e = self.entry(name)?;
        let row = e.len / e.shape[0];
        let mut buf = vec![0u8; (rows * row) as usize];
        let sh = &self.shards[e.shard];
        sh.file.read_exact_at(&mut buf, e.start + r0 * row).map_err(|err| FormatError::io(sh.path.display(), err))?;
        crate::pagecache::drop_range(&sh.file, e.start + r0 * row, rows * row);
        Ok(buf)
    }

    /// The bytes of a tensor whose values go into the artifact: a BF16, F32 or E4M3 tensor with a
    /// NaN or an infinity is refused, by name and position.
    pub fn read_finite(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let e = self.entry(name)?;
        let b = self.read(name)?;
        let found = match e.dtype.as_str() {
            "BF16" => raw::first_non_finite(&b, 2),
            "F32" => raw::first_non_finite(&b, 4),
            "F8_E4M3" => fp8::first_nan(&b).map(|i| (i, f32::NAN)),
            _ => None,
        };
        match found {
            Some((i, v)) => Err(FormatError::Inventory(not_finite(name, &e.shape, i, v))),
            None => Ok(b),
        }
    }

    /// Reads a BF16 or F32 tensor as FP32, refusing values that are not finite.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, FormatError> {
        let dtype = self.entry(name)?.dtype.clone();
        let b = self.read_finite(name)?;
        match dtype.as_str() {
            "BF16" => Ok(bf16_slice_to_f32(&b)),
            "F32" => Ok(f32_slice(&b)),
            d => Err(FormatError::Inventory(format!("{name}: dtype {d} is not a float type"))),
        }
    }

    pub fn file(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let p = self.dir.join(name);
        std::fs::read(&p).map_err(|e| FormatError::io(p.display(), e))
    }

    pub fn file_len(&self, name: &str) -> Result<u64, FormatError> {
        let p = self.dir.join(name);
        Ok(std::fs::metadata(&p).map_err(|e| FormatError::io(p.display(), e))?.len())
    }
}

/// Serialises tensors into one SafeTensors file (the tiny fixture's checkpoint).
pub fn encode(tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for (name, dtype, shape, data) in tensors {
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len() as u64]}));
        off += data.len() as u64;
    }
    header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_parse_and_pread() {
        let dir = tempfile::tempdir().unwrap();
        let t = vec![
            ("a.weight".to_string(), "BF16", vec![2, 2], vec![0x80, 0x3F, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40]),
            ("b".to_string(), "F32", vec![1], 0.5f32.to_le_bytes().to_vec()),
        ];
        std::fs::write(dir.path().join("consolidated-00001-of-00001.safetensors"), encode(&t)).unwrap();
        let c = Checkpoint::open(dir.path()).unwrap();
        assert_eq!(c.read_f32("a.weight").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(c.read_rows("a.weight", 1, 1).unwrap(), vec![0x40, 0x40, 0x80, 0x40]);
        assert_eq!(c.read_f32("b").unwrap(), vec![0.5]);
        assert!(c.expect("a.weight", &[2, 2], "BF16").is_ok());
        assert!(matches!(c.expect("a.weight", &[4], "BF16"), Err(FormatError::Inventory(_))));
        assert!(c.entry("missing").is_err());
    }
}

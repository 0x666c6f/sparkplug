//! SafeTensors shards: headers parsed up front (8-byte length + JSON), tensors read by `pread`.
//!
//! Only its header says which bytes of a shard are which weights. So a header has to describe its file as the
//! format asks: a name comes once, a tensor has the bytes that its type and shape take, and the tensors lie one
//! after another from the first byte of the data to the last. A checkpoint is refused when it is opened if one
//! of its headers does not, or if two of its shards have the same tensor: converted all the same, it would be a
//! model that nobody trained, and an artifact that verifies against it.
use std::collections::btree_map::{BTreeMap, Entry};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::de::{Deserializer, Error, IgnoredAny, MapAccess, Visitor};
use serde::Deserialize;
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
    /// No overflow: a header with a shape of more elements than a `u64` counts is refused.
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

/// The longest header that is read.
const MAX_HEADER: u64 = 256 << 20;

/// The bits of an element, for the types that the format has. `None` for one that came later.
pub fn dtype_bits(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F8_E4M3FNUZ" | "F8_E5M2FNUZ" => 8,
        "BF16" | "F16" | "I16" | "U16" => 16,
        "F32" | "I32" | "U32" => 32,
        "F64" | "I64" | "U64" | "C64" => 64,
        _ => return None,
    })
}

/// Whether a tensor of this type and shape takes `len` bytes. Of a type that is not known the bytes are not
/// checked, but its elements have to be countable all the same.
fn takes(dtype: &str, shape: &[u64], len: u64) -> bool {
    // Without the dimensions of 0, or their place among the others would decide whether the product overflows.
    let Some(n) = shape.iter().filter(|d| **d > 0).try_fold(1u64, |n, d| n.checked_mul(*d)) else { return false };
    let n = if shape.contains(&0) { 0 } else { n };
    dtype_bits(dtype).is_none_or(|bits| u128::from(n) * u128::from(bits) == u128::from(len) * 8)
}

/// What a header says of a tensor. The derived code refuses a field that is there twice.
#[derive(Deserialize)]
#[serde(expecting = "an object of dtype, shape and data_offsets")]
struct Described {
    dtype: String,
    shape: Vec<u64>,
    /// Its first byte and the one behind its last, counted from the first byte of the data.
    data_offsets: [u64; 2],
    /// Fields that the format does not know are let be. Without this one, the derived code would also take an
    /// array of the three above for a tensor.
    #[serde(flatten)]
    _rest: HashMap<String, IgnoredAny>,
}

/// The tensors of a header by name. A name that is there twice is refused: a map of `serde_json` keeps the last
/// of the two and does not tell.
struct Header(BTreeMap<String, Described>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Header, D::Error> {
        d.deserialize_map(Header(BTreeMap::new()))
    }
}

impl<'de> Visitor<'de> for Header {
    type Value = Header;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object of tensors")
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Header, A::Error> {
        while let Some(name) = map.next_key::<String>()? {
            if name == "__metadata__" {
                map.next_value::<IgnoredAny>()?;
                continue;
            }
            let t = map.next_value().map_err(|e| A::Error::custom(format!("{name}: {e}")))?;
            match self.0.entry(name) {
                Entry::Vacant(v) => v.insert(t),
                Entry::Occupied(o) => return Err(A::Error::custom(format!("{} is there twice", o.key()))),
            };
        }
        Ok(self)
    }
}

/// Reads the header of a shard and holds it against the file. Returns the size of the file, and its tensors in
/// the order of their bytes.
fn parse_header(path: &Path, shard: usize, file: &File) -> Result<(u64, Vec<(String, StEntry)>), FormatError> {
    let io = |e| FormatError::io(path.display(), e);
    let refuse = |why: String| FormatError::Inventory(format!("{}: {why}", path.display()));
    let bytes = file.metadata().map_err(io)?.len();
    if bytes < 8 {
        return Err(refuse(format!("{bytes} bytes are too few for a SafeTensors file")));
    }
    let mut lb = [0u8; 8];
    file.read_exact_at(&mut lb, 0).map_err(io)?;
    let n = u64::from_le_bytes(lb);
    if n > MAX_HEADER || n > bytes - 8 {
        return Err(refuse(format!("implausible SafeTensors header length {n}")));
    }
    let mut hb = vec![0u8; n as usize];
    file.read_exact_at(&mut hb, 8).map_err(io)?;
    let Header(described) = serde_json::from_slice(&hb).map_err(|e| refuse(format!("header JSON: {e}")))?;

    // Each tensor by itself. Its offsets can be any `u64`: they are added to nothing before they are known to
    // lie in the file.
    let (data, data_len) = (8 + n, bytes - 8 - n);
    let mut tensors = Vec::with_capacity(described.len());
    for (name, Described { dtype, shape, data_offsets: [b, e], .. }) in described {
        if b > e || e > data_len {
            return Err(refuse(format!("{name} lies outside the file: bytes {b} to {e} of {data_len}")));
        }
        let len = e - b;
        if !takes(&dtype, &shape, len) {
            return Err(refuse(format!("{name}: {len} bytes are not {dtype} {shape:?}")));
        }
        tensors.push((name, StEntry { dtype, shape, shard, start: data + b, len }));
    }

    // And all of them together: each begins where the one before it ends, and the file ends with the last.
    tensors.sort_by_key(|(_, t)| (t.start, t.len));
    let (mut last, mut end) = ("", 0);
    for (name, b, len) in tensors.iter().map(|(name, t)| (name.as_str(), t.start - data, t.len)).chain([("", data_len, 0)]) {
        if b < end {
            return Err(refuse(format!("{name} begins at byte {b} of the data, inside {last}")));
        }
        if b > end {
            return Err(refuse(format!("bytes {end} to {b} of the data belong to no tensor")));
        }
        (last, end) = (name, b + len);
    }
    Ok((bytes, tensors))
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint, FormatError> {
        let files: Vec<PathBuf> =
            std::fs::read_dir(dir).and_then(|entries| entries.map(|e| Ok(e?.path())).collect()).map_err(|e| FormatError::io(dir.display(), e))?;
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
        let mut tensors: HashMap<String, StEntry> = HashMap::new();
        let mut shards: Vec<Shard> = Vec::new();
        for (i, p) in names.into_iter().enumerate() {
            let file = File::open(&p).map_err(|e| FormatError::io(p.display(), e))?;
            let (bytes, found) = parse_header(&p, i, &file)?;
            for (name, e) in found {
                // As when a directory still has shards of an earlier download. The order of the file names does
                // not say which of the two is meant.
                if let Some(first) = tensors.get(&name) {
                    let first = shards[first.shard].path.display();
                    return Err(FormatError::Inventory(format!("{}: {name} is in {first} as well", p.display())));
                }
                tensors.insert(name, e);
            }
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

    /// Reads rows `[r0, r0 + rows)` of a tensor; its first dimension counts them. Those it does not have are
    /// refused: the bytes behind it are the next tensor's.
    pub fn read_rows(&self, name: &str, r0: u64, rows: u64) -> Result<Vec<u8>, FormatError> {
        let e = self.entry(name)?;
        let n = e.shape.first().copied().unwrap_or(0);
        if r0.checked_add(rows).is_none_or(|end| end > n) {
            return Err(FormatError::Inventory(format!("{name} has no rows {r0} to {}: its shape is {:?}", r0.saturating_add(rows), e.shape)));
        }
        let row = e.len.checked_div(n).unwrap_or(0);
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

    /// A file that a checkpoint need not have. One that is there and cannot be read is an error all the same, and
    /// so is a link to a file that is gone: what it says would be missing from the artifact, and nobody would know.
    pub fn file_if_any(&self, name: &str) -> Result<Option<Vec<u8>>, FormatError> {
        let p = self.dir.join(name);
        match std::fs::read(&p) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && std::fs::symlink_metadata(&p).is_err() => Ok(None),
            Err(e) => Err(FormatError::io(p.display(), e)),
        }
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
    use crate::fixture::Rng;

    /// A file with this header and `data` bytes behind it.
    fn shard(header: &str, data: usize) -> Vec<u8> {
        [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &vec![0x5A; data]].concat()
    }

    /// Opens a checkpoint of these files. They are gone from their directory afterwards; the shards stay open.
    fn open(files: &[(&str, &[u8])]) -> Result<Checkpoint, FormatError> {
        let dir = tempfile::tempdir().unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        Checkpoint::open(dir.path())
    }

    /// Why a checkpoint of these files is refused: for what is in them (exit 7), not for how they were read.
    fn refusal(files: &[(&str, &[u8])]) -> String {
        match open(files) {
            Err(FormatError::Inventory(m)) => m,
            Err(e) => panic!("not an inventory error: {e}"),
            Ok(ck) => panic!("accepted: {:?}", ck.tensors),
        }
    }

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

    /// Headers that say of the bytes behind them what cannot be, one fault each. An offset of 2^64 - 8 is
    /// where adding the header's length comes round to the header itself, and a shape of 2^32 by 2^32 is
    /// where the number of elements comes round to 0.
    #[test]
    fn a_header_that_does_not_describe_its_file_is_refused() {
        let a = r#""a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}"#;
        let with = |b: &str| format!("{{{a},{b}}}");
        let one = |dtype: &str, shape: &str, offsets: &str| format!(r#"{{"a":{{"dtype":{dtype},"shape":{shape},"data_offsets":{offsets}}}}}"#);
        for (header, data, why) in [
            // Bytes that two tensors have.
            (with(r#""b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}"#), 6, "b begins at byte 2 of the data, inside a"),
            (with(r#""b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}"#), 4, "b begins at byte 0 of the data, inside a"),
            (with(r#""b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}"#), 4, "b begins at byte 1 of the data, inside a"),
            (with(r#""b":{"dtype":"U8","shape":[0],"data_offsets":[2,2]}"#), 4, "b begins at byte 2 of the data, inside a"),
            // Bytes that none has: before the first, between two, behind the last, and all of them.
            (one(r#""U8""#, "[4]", "[4,8]"), 8, "bytes 0 to 4 of the data belong to no tensor"),
            (with(r#""b":{"dtype":"U8","shape":[4],"data_offsets":[6,10]}"#), 10, "bytes 4 to 6 of the data belong to no tensor"),
            (format!("{{{a}}}"), 5, "bytes 4 to 5 of the data belong to no tensor"),
            ("{}".into(), 3, "bytes 0 to 3 of the data belong to no tensor"),
            // Bytes that the file does not have.
            (format!("{{{a}}}"), 3, "a lies outside the file: bytes 0 to 4 of 3"),
            (one(r#""U8""#, "[4]", "[4,0]"), 4, "a lies outside the file: bytes 4 to 0 of 4"),
            (one(r#""U8""#, "[4]", "[18446744073709551608,18446744073709551612]"), 4, "a lies outside the file"),
            (one(r#""U8""#, "[4]", "[0,18446744073709551615]"), 4, "a lies outside the file"),
            // Another number of bytes than the type and the shape take.
            (one(r#""U8""#, "[5]", "[0,4]"), 4, "a: 4 bytes are not U8 [5]"),
            (one(r#""BF16""#, "[4]", "[0,4]"), 4, "a: 4 bytes are not BF16 [4]"),
            (one(r#""F8_E8M0""#, "[5]", "[0,4]"), 4, "a: 4 bytes are not F8_E8M0 [5]"),
            (one(r#""C64""#, "[1]", "[0,4]"), 4, "a: 4 bytes are not C64 [1]"),
            (one(r#""F4""#, "[7]", "[0,4]"), 4, "a: 4 bytes are not F4 [7]"),
            (one(r#""U8""#, "[4294967296,4294967296]", "[0,0]"), 0, "a: 0 bytes are not U8 [4294967296, 4294967296]"),
            (one(r#""BF16""#, "[9223372036854775808]", "[0,0]"), 0, "a: 0 bytes are not BF16 [9223372036854775808]"),
            (one(r#""NEW""#, "[4294967296,4294967296]", "[0,4]"), 4, "a: 4 bytes are not NEW [4294967296, 4294967296]"),
            (one(r#""U8""#, "[0,4294967296,4294967296]", "[0,0]"), 0, "a: 0 bytes are not U8 [0, 4294967296, 4294967296]"),
            (one(r#""U8""#, "[4294967296,4294967296,0]", "[0,0]"), 0, "a: 0 bytes are not U8 [4294967296, 4294967296, 0]"),
            // A name or a field that is there twice: which one is meant?
            (with(r#""a":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}"#), 6, "a is there twice"),
            (with(r#""a":{"dtype":"I8","shape":[4],"data_offsets":[0,4]}"#), 4, "a is there twice"),
            (r#"{"a":{"dtype":"U8","shape":[4],"shape":[2,2],"data_offsets":[0,4]}}"#.into(), 4, "a: duplicate field `shape`"),
            // Something else than a type, a shape and two offsets.
            (one(r#""U8""#, "[4]", "[0,4,8]"), 4, "header JSON: a: "),
            (one(r#""U8""#, "[4]", "[0]"), 4, "header JSON: a: "),
            (one(r#""U8""#, "[4]", "[-4,0]"), 4, "header JSON: a: "),
            (one(r#""U8""#, "[4]", "[0,4.0]"), 4, "header JSON: a: "),
            (one(r#""U8""#, "[4]", "[0,18446744073709551616]"), 4, "header JSON: a: "),
            (one(r#""U8""#, "4", "[0,4]"), 4, "header JSON: a: "),
            (one("8", "[4]", "[0,4]"), 4, "header JSON: a: "),
            (r#"{"a":{"shape":[4],"data_offsets":[0,4]}}"#.into(), 4, "header JSON: a: missing field `dtype`"),
            (r#"{"a":["U8",[4],[0,4]]}"#.into(), 4, "header JSON: a: invalid type: sequence, expected an object of dtype, shape and data_offsets"),
            (r#"{"a":null}"#.into(), 0, "header JSON: a: invalid type: null, expected an object of dtype, shape and data_offsets"),
            ("[]".into(), 0, "header JSON"),
            (with(""), 4, "header JSON"),
            (format!("{{{a}}}}}"), 4, "header JSON"),
            (format!("{{{a}"), 4, "header JSON"),
        ] {
            let m = refusal(&[("model.safetensors", &shard(&header, data))]);
            assert!(m.contains("model.safetensors: ") && m.contains(why), "{header}: {m}");
        }
    }

    /// Eight elements of a type take as many bytes as one has bits.
    #[test]
    fn every_type_of_the_format_has_its_size() {
        let types: [(usize, &[&str]); 6] = [
            (4, &["F4"]),
            (6, &["F6_E2M3", "F6_E3M2"]),
            (8, &["BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ"]),
            (16, &["I16", "U16", "F16", "BF16"]),
            (32, &["I32", "U32", "F32"]),
            (64, &["I64", "U64", "F64", "C64"]),
        ];
        for (bits, dtype) in types.iter().flat_map(|(bits, names)| names.iter().map(move |n| (*bits, n))) {
            let file = |len: usize| shard(&format!(r#"{{"a":{{"dtype":"{dtype}","shape":[2,4],"data_offsets":[0,{len}]}}}}"#), len);
            assert_eq!(open(&[("model.safetensors", &file(bits))]).unwrap().read("a").unwrap().len(), bits, "{dtype}");
            for len in [bits - 1, bits + 1] {
                let m = refusal(&[("model.safetensors", &file(len))]);
                assert!(m.ends_with(&format!("a: {len} bytes are not {dtype} [2, 4]")), "{m}");
            }
        }
    }

    /// A download that broke off, or no SafeTensors file at all.
    #[test]
    fn a_file_without_its_whole_header_is_refused() {
        let length = |n: u64, rest: usize| [&n.to_le_bytes()[..], &vec![b' '; rest]].concat();
        for (file, why) in [
            (vec![], "0 bytes are too few for a SafeTensors file"),
            (vec![2, 0, 0, 0, 0, 0, 0], "7 bytes are too few for a SafeTensors file"),
            (length(1, 0), "implausible SafeTensors header length 1"),
            (length(3, 2), "implausible SafeTensors header length 3"),
            (length(u64::MAX, 8), "implausible SafeTensors header length 18446744073709551615"),
            (length(0, 0), "header JSON"),
            (length(8, 8), "header JSON"),
        ] {
            let m = refusal(&[("model.safetensors", &file)]);
            assert!(m.contains(why), "{file:?}: {m}");
        }
        // One that is there, and longer than any that is read. (The file has a hole in place of it.)
        let dir = tempfile::tempdir().unwrap();
        let f = File::create(dir.path().join("model.safetensors")).unwrap();
        f.write_all_at(&(MAX_HEADER + 1).to_le_bytes(), 0).unwrap();
        f.set_len(8 + MAX_HEADER + 1).unwrap();
        let e = Checkpoint::open(dir.path()).unwrap_err();
        assert!(matches!(&e, FormatError::Inventory(m) if m.ends_with("implausible SafeTensors header length 268435457")), "{e}");
    }

    /// What is unusual and allowed: scalars, tensors without elements, more fields than the three, metadata
    /// of any kind, types that came later, a header in another order than the data and with or without padding.
    #[test]
    fn what_the_format_allows_is_read() {
        let header = r#"{"z":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"__metadata__":null,
            "scalar":{"dtype":"F32","shape":[],"data_offsets":[5,9]},"later":{"dtype":"NEW","shape":[7],"data_offsets":[3,5]},
            "none":{"dtype":"BF16","shape":[4,0,4294967296],"data_offsets":[3,3],"note":{"any":["thing"]}},
            "first":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"last":{"dtype":"U8","shape":[0],"data_offsets":[13,13]},
            "half":{"dtype":"F4","shape":[2,3],"data_offsets":[9,12]},"e8m0":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[12,13]}}"#;
        for padding in ["", " ", "\n      "] {
            let mut file = shard(&format!("{header}{padding}"), 13);
            let data = file.len() - 13;
            (0..13).for_each(|i| file[data + i] = i as u8);
            let ck = open(&[("model.safetensors", &file)]).unwrap();
            let elems = |name: &str| ck.entry(name).unwrap().elems();
            assert_eq!((ck.tensors.len(), elems("scalar"), elems("none"), elems("half")), (8, 1, 0, 6));
            assert_eq!((ck.read("z").unwrap(), ck.read("later").unwrap()), (vec![0, 1, 2], vec![3, 4]));
            assert_eq!((ck.read("scalar").unwrap(), ck.read("half").unwrap()), (vec![5, 6, 7, 8], vec![9, 10, 11]));
            assert_eq!((ck.read("e8m0").unwrap(), ck.read("last").unwrap(), ck.read("none").unwrap()), (vec![12], vec![], vec![]));
        }
        assert!(open(&[("model.safetensors", &shard("{}", 0))]).unwrap().tensors.is_empty());
    }

    /// Tensors of two shards, and one that both have. Whose name sorts last used to win.
    #[test]
    fn a_tensor_has_one_shard() {
        let file = |names: &[&str], byte: u8| encode(&names.iter().map(|n| (n.to_string(), "U8", vec![2], vec![byte; 2])).collect::<Vec<_>>());
        let ck = open(&[("model-1.safetensors", &file(&["a", "b"], 1)), ("model-2.safetensors", &file(&["c"], 2))]).unwrap();
        assert_eq!((ck.read("b").unwrap(), ck.read("c").unwrap()), (vec![1; 2], vec![2; 2]));
        // Even one that says the same: they are not two shards of a checkpoint.
        for byte in [1, 2] {
            let m = refusal(&[("model-1.safetensors", &file(&["a", "b"], 1)), ("model-2.safetensors", &file(&["c", "b"], byte))]);
            let (at, first) = (m.find("model-2.safetensors: b is in ").unwrap(), m.find("model-1.safetensors").unwrap());
            assert!(at < first, "{m}");
        }
        // Of the two layouts only one is read: a release may have both.
        let ck = open(&[("consolidated.safetensors", &file(&["a"], 1)), ("model.safetensors", &file(&["a"], 2))]).unwrap();
        assert_eq!((ck.read("a").unwrap(), ck.layout), (vec![1; 2], SourceLayout::Consolidated));
    }

    /// The bytes behind a tensor are the next one's: a row too many would be read from there.
    #[test]
    fn rows_that_a_tensor_does_not_have_are_refused() {
        let t = |name: &str, shape: &[u64], bytes: std::ops::Range<u8>| (name.to_string(), "U8", shape.to_vec(), bytes.collect::<Vec<u8>>());
        let list = [t("a", &[3, 2], 0..6), t("b", &[2, 1, 2], 6..10), t("empty", &[0, 2], 0..0), t("scalar", &[], 10..11)];
        let ck = open(&[("model.safetensors", &encode(&list))]).unwrap();
        assert_eq!((ck.read_rows("a", 1, 2).unwrap(), ck.read_rows("b", 1, 1).unwrap()), (vec![2, 3, 4, 5], vec![8, 9]));
        for (name, r0) in [("a", 0), ("a", 3), ("empty", 0), ("scalar", 0)] {
            assert_eq!(ck.read_rows(name, r0, 0).unwrap(), Vec::<u8>::new(), "{name}");
        }
        for (name, r0, rows) in [("a", 3, 1), ("a", 2, 2), ("a", 0, 4), ("a", 4, 0), ("a", u64::MAX, 2), ("a", 1, u64::MAX), ("empty", 0, 1), ("scalar", 0, 1)]
        {
            match ck.read_rows(name, r0, rows) {
                Err(FormatError::Inventory(m)) => assert!(m.starts_with(&format!("{name} has no rows {r0} to ")), "{m}"),
                other => panic!("{name} {r0} {rows}: {other:?}"),
            }
        }
    }

    /// Checkpoints with up to three faults at random. One that is read all the same gives every byte of its
    /// data to one tensor, and each tensor the bytes that its type and shape take. In a test build a sum or
    /// a product that overflows panics, so none did.
    #[test]
    fn a_damaged_checkpoint_is_refused_or_still_whole() {
        const TYPES: [(&str, u128); 5] = [("U8", 1), ("BF16", 2), ("F32", 4), ("I64", 8), ("F8_E8M0", 1)];
        let mut rng = Rng::new(162);
        let mut below = |n: u64| rng.next_u64() % n;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let (mut whole, mut refused) = (0, 0);
        for round in 0..4000 {
            let (mut list, mut data) = (vec![], 0u64);
            for i in 0..1 + below(4) {
                let (dtype, size) = TYPES[below(5) as usize];
                let shape: Vec<u64> = (0..below(4)).map(|_| below(4)).collect();
                let len = shape.iter().product::<u64>() * size as u64;
                list.push((format!("t{i}"), dtype, shape, [data, data + len]));
                data += len;
            }
            let faults = below(4);
            for _ in 0..faults {
                let any = below(list.len() as u64) as usize;
                let number = match below(3) {
                    0 => below(data + 2),
                    1 => 1 << below(64),
                    _ => u64::MAX - below(64),
                };
                match below(8) {
                    0 => list[any].3[below(2) as usize] = number,
                    1 => list[any].2.push(number),
                    2 => list[any].3 = list[0].3,
                    3 => list[any].0 = list[0].0.clone(),
                    4 => list[any].1 = TYPES[below(5) as usize].0,
                    5 => data = below(data + 8),
                    // This one and all behind it begin too early: it shares bytes with the one before it, and
                    // no byte is left over.
                    6 => {
                        let by = 1 + below(4);
                        list[any..].iter_mut().for_each(|t| t.3 = t.3.map(|o| o.saturating_sub(by)));
                        data = data.saturating_sub(by);
                    }
                    _ => drop(list.remove(any)),
                }
                if list.is_empty() {
                    break;
                }
            }
            let entry = |(n, d, s, o): &(String, &str, Vec<u64>, [u64; 2])| format!(r#""{n}":{{"dtype":"{d}","shape":{s:?},"data_offsets":{o:?}}}"#);
            let mut file = shard(&format!("{{{}}}", list.iter().map(entry).collect::<Vec<_>>().join(",")), data as usize);
            // And one bit of the length or the header, now and then.
            let bit = below(4) == 0;
            if bit {
                let at = below(file.len() as u64 - data) as usize;
                file[at] ^= 1 << below(8);
            }
            std::fs::write(&path, &file).unwrap();
            let ck = match Checkpoint::open(dir.path()) {
                Ok(ck) => ck,
                Err(FormatError::Inventory(m)) => {
                    assert!(faults > 0 || bit, "round {round}: {m}");
                    refused += 1;
                    continue;
                }
                Err(e) => panic!("round {round}: {e}"),
            };
            whole += 1;
            let begin = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
            let mut owners = vec![0; file.len() - begin];
            for (name, t) in &ck.tensors {
                let at = t.start as usize - begin;
                owners[at..at + t.len as usize].iter_mut().for_each(|n| *n += 1);
                if let Some((_, size)) = TYPES.iter().find(|(d, _)| *d == t.dtype) {
                    assert_eq!(t.shape.iter().map(|&d| d as u128).product::<u128>() * size, t.len as u128, "round {round}: {name}");
                }
                assert_eq!(ck.read(name).unwrap(), file[t.start as usize..][..t.len as usize], "round {round}: {name}");
            }
            assert!(owners.iter().all(|n| *n == 1), "round {round}: {:?}", ck.tensors);
        }
        assert!(whole > 800 && refused > 800, "{whole} whole, {refused} refused");
    }
}

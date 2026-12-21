//! The Hugging Face drafter files, tensor by tensor (ADR-013 §2.2).
//!
//! `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` at revision `5d434e03…` holds two SafeTensors
//! files of 25 tensors each and **no `config.json`** (HTTP 404): the configuration is the tensor
//! shapes, the `__metadata__` block and the engine's tap constant. Everything here was read from
//! the two headers (HTTP range requests of their first 3,056 bytes), not from the payloads.
//!
//! 24 of the 25 tensors replace tensors sparkplug's MTP block already has; `mtp_fc_3tap.weight` is
//! new. What the overlay does not carry stays the checkpoint's: the routed experts, router biases,
//! the DSA indexer and its norms, the embedding and the head.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};

use crate::arch::Eagle3Arch;

pub const HF_REPO: &str = "andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap";
pub const HF_REVISION: &str = "5d434e0318b4f472a320b29fa1c497232aeb57e4";

/// One published file: name, size, header length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfFile {
    pub name: &'static str,
    pub bytes: u64,
    pub header_bytes: u64,
}

/// The two drafters: trained against the stock checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
/// the one sparkplug serves) and against Blackfrost Research's derisked fine-tune of it. Same
/// tensors, same shapes; the headers differ only in their metadata strings.
pub const HF_FILES: [HfFile; 2] = [
    HfFile { name: "eagle3_v7_stock_wild_full3600.safetensors", bytes: 219_652_592, header_bytes: 3_048 },
    HfFile { name: "eagle3_v7_blackfrost_wild_full3600.safetensors", bytes: 219_652_600, header_bytes: 3_056 },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dtype {
    Bf16,
    F32,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "BF16",
            Dtype::F32 => "F32",
        }
    }
    pub fn parse(s: &str) -> Option<Dtype> {
        match s {
            "BF16" => Some(Dtype::Bf16),
            "F32" => Some(Dtype::F32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl HfTensor {
    pub fn bytes(&self) -> u64 {
        (self.shape.iter().product::<usize>() * self.dtype.size()) as u64
    }
}

/// The block's prefix in HF names.
pub const BLOCK: &str = "mtp_layers.0.";

/// The 25 tensors for `a`, in name order.
pub fn hf_tensors(a: &Eagle3Arch) -> Vec<HfTensor> {
    let (d, q, hd, e, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.experts, a.expert.k_lat, a.shared_hidden);
    let t = |name: &str, dtype, shape: &[usize]| HfTensor { name: name.to_string(), dtype, shape: shape.to_vec() };
    let b = |name: &str| format!("{BLOCK}{name}");
    let mut v = vec![
        t("mtp_fc_3tap.weight", Dtype::Bf16, &[d, 3 * d]),
        t("mtp_linear.weight", Dtype::Bf16, &[d, 2 * d]),
        t("mtp_linear.qscale_weight", Dtype::F32, &[d, 2 * d / 32]),
        t("mtp_norm.weight", Dtype::Bf16, &[d]),
        t("mtp_norm_e.weight", Dtype::Bf16, &[d]),
        t("mtp_norm_h.weight", Dtype::Bf16, &[d]),
        t(&b("attention.wq.weight"), Dtype::Bf16, &[q, d]),
        t(&b("attention.wk.weight"), Dtype::Bf16, &[hd, d]),
        t(&b("attention.wv.weight"), Dtype::Bf16, &[hd, d]),
        t(&b("attention.wo.weight"), Dtype::Bf16, &[d, q]),
        t(&b("attention.wq.qscale_weight"), Dtype::F32, &[q, d / 32]),
        t(&b("attention.wk.qscale_weight"), Dtype::F32, &[hd, d / 32]),
        t(&b("attention.wv.qscale_weight"), Dtype::F32, &[hd, d / 32]),
        t(&b("attention.wo.qscale_weight"), Dtype::F32, &[d, q / 32]),
        t(&b("attention_norm.weight"), Dtype::Bf16, &[d]),
        t(&b("ffn_norm.weight"), Dtype::Bf16, &[d]),
        t(&b("shortcut_moe_pre_norm.weight"), Dtype::Bf16, &[d]),
        t(&b("gate.weight"), Dtype::Bf16, &[e, d]),
        t(&b("routed_expert_down_proj.weight"), Dtype::Bf16, &[lat, d]),
        t(&b("routed_expert_norm.weight"), Dtype::Bf16, &[lat]),
        t(&b("routed_expert_up_proj.weight"), Dtype::Bf16, &[d, lat]),
        t(&b("shared_experts.w1.weight"), Dtype::Bf16, &[sh, d]),
        t(&b("shared_experts.w2.weight"), Dtype::Bf16, &[d, sh]),
        t(&b("shared_experts.w1.qscale_weight"), Dtype::F32, &[sh, d / 32]),
        t(&b("shared_experts.w2.qscale_weight"), Dtype::F32, &[d, sh / 32]),
    ];
    v.sort_by(|x, y| x.name.cmp(&y.name));
    v
}

/// The payload order of the `safetensors` serializer: larger dtypes first, then names in byte
/// order; each tensor's `[begin, end)` in the payload.
pub fn file_layout(a: &Eagle3Arch) -> Vec<(HfTensor, u64, u64)> {
    let mut v = hf_tensors(a);
    v.sort_by(|x, y| y.dtype.cmp(&x.dtype).then(x.name.cmp(&y.name)));
    let mut off = 0;
    v.into_iter()
        .map(|t| {
            let b = t.bytes();
            off += b;
            (t, off - b, off)
        })
        .collect()
}

/// Payload bytes of one file.
pub fn payload_bytes(a: &Eagle3Arch) -> u64 {
    hf_tensors(a).iter().map(|t| t.bytes()).sum()
}

/// The training record in a file's `__metadata__`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingMeta {
    pub method: String,
    pub n_taps: u32,
    /// `val_alpha`, per draft position as the file reports it. Read as conditional or as
    /// unconditional rates, positions 2… do not reproduce the file's own `E[L]` (ADR-013 §2.2), so
    /// only position 1 is used.
    pub val_alpha: Vec<f64>,
    /// `(K, E[accepted length])` from the file, for the chain lengths it reports.
    pub val_e_l: Vec<(u32, f64)>,
}

/// Errors reading a drafter file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HfError {
    Header(String),
    Inventory(String),
    Io(String),
}

impl std::fmt::Display for HfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HfError::Header(s) => write!(f, "SafeTensors header: {s}"),
            HfError::Inventory(s) => write!(f, "drafter inventory: {s}"),
            HfError::Io(s) => write!(f, "I/O: {s}"),
        }
    }
}

impl std::error::Error for HfError {}

/// A parsed header: entries `(name, dtype, shape, begin, end)` and the metadata.
#[derive(Debug, Clone)]
pub struct Header {
    pub entries: Vec<(String, String, Vec<usize>, u64, u64)>,
    pub meta: serde_json::Map<String, serde_json::Value>,
}

/// Parses the JSON of a SafeTensors header (the bytes after the 8-byte length).
pub fn parse_header(json: &[u8]) -> Result<Header, HfError> {
    let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| HfError::Header(e.to_string()))?;
    let obj = v.as_object().ok_or_else(|| HfError::Header("not an object".into()))?;
    let mut entries = Vec::new();
    let mut meta = serde_json::Map::new();
    for (name, t) in obj {
        if name == "__metadata__" {
            meta = t.as_object().cloned().unwrap_or_default();
            continue;
        }
        let bad = || HfError::Header(format!("malformed entry {name}"));
        let dtype = t["dtype"].as_str().ok_or_else(bad)?.to_string();
        let shape = t["shape"].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().map(|v| v as usize).ok_or_else(bad)).collect::<Result<Vec<_>, _>>()?;
        let o = t["data_offsets"].as_array().ok_or_else(bad)?;
        let (b, e) = (o.first().and_then(|x| x.as_u64()).ok_or_else(bad)?, o.get(1).and_then(|x| x.as_u64()).ok_or_else(bad)?);
        entries.push((name.clone(), dtype, shape, b, e));
    }
    entries.sort_by_key(|e| e.3);
    Ok(Header { entries, meta })
}

/// Checks a header against the inventory of `a`: every tensor present once, with its dtype, shape
/// and payload range; nothing else.
pub fn check_header(a: &Eagle3Arch, h: &Header) -> Result<(), HfError> {
    let want = file_layout(a);
    if h.entries.len() != want.len() {
        return Err(HfError::Inventory(format!("{} tensors, expected {}", h.entries.len(), want.len())));
    }
    for ((name, dtype, shape, b, e), (t, wb, we)) in h.entries.iter().zip(&want) {
        if *name != t.name || dtype != t.dtype.name() || *shape != t.shape || (*b, *e) != (*wb, *we) {
            return Err(HfError::Inventory(format!(
                "{name} {dtype} {shape:?} [{b}, {e}) where {} {} {:?} [{wb}, {we}) was expected",
                t.name,
                t.dtype.name(),
                t.shape
            )));
        }
    }
    Ok(())
}

fn floats(v: Option<&serde_json::Value>) -> Vec<f64> {
    v.and_then(|x| x.as_str()).and_then(|s| serde_json::from_str::<Vec<f64>>(s).ok()).unwrap_or_default()
}

/// The training record of a header's metadata (values are strings in SafeTensors metadata).
pub fn training_meta(h: &Header) -> TrainingMeta {
    let s = |k: &str| h.meta.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let mut val_e_l: Vec<(u32, f64)> =
        h.meta.iter().filter_map(|(k, v)| Some((k.strip_prefix("val_E_L_K")?.parse().ok()?, v.as_str()?.parse().ok()?))).collect();
    val_e_l.sort_by_key(|x| x.0);
    TrainingMeta { method: s("method"), n_taps: s("n_taps").parse().unwrap_or(0), val_alpha: floats(h.meta.get("val_alpha")), val_e_l }
}

/// A drafter file opened for reading: its header checked against the architecture.
pub struct HfOverlay {
    file: File,
    data_start: u64,
    header: Header,
}

impl HfOverlay {
    pub fn open(path: &Path, a: &Eagle3Arch) -> Result<HfOverlay, HfError> {
        let io = |e: std::io::Error| HfError::Io(format!("{}: {e}", path.display()));
        let file = File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        let mut lb = [0u8; 8];
        file.read_exact_at(&mut lb, 0).map_err(io)?;
        let n = u64::from_le_bytes(lb);
        if n > 1 << 20 || 8 + n > len {
            return Err(HfError::Header(format!("implausible header length {n}")));
        }
        let mut hb = vec![0u8; n as usize];
        file.read_exact_at(&mut hb, 8).map_err(io)?;
        let header = parse_header(&hb)?;
        check_header(a, &header)?;
        if 8 + n + payload_bytes(a) != len {
            return Err(HfError::Inventory(format!("file of {len} bytes, header and payload make {}", 8 + n + payload_bytes(a))));
        }
        Ok(HfOverlay { file, data_start: 8 + n, header })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// A BF16 or F32 tensor as FP32.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, HfError> {
        let (_, dtype, _, b, e) = self.header.entries.iter().find(|x| x.0 == name).ok_or_else(|| HfError::Inventory(format!("no tensor {name}")))?;
        let mut buf = vec![0u8; (e - b) as usize];
        self.file.read_exact_at(&mut buf, self.data_start + b).map_err(|err| HfError::Io(format!("{name}: {err}")))?;
        Ok(match dtype.as_str() {
            "BF16" => bf16_slice_to_f32(&buf),
            _ => f32_slice(&buf),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_published_layout_is_reproduced_byte_for_byte() {
        let a = Eagle3Arch::nemochonk_nano();
        let lay = file_layout(&a);
        assert_eq!(lay.len(), 25);
        assert_eq!(payload_bytes(&a), 219_649_536);
        for f in HF_FILES {
            assert_eq!(f.bytes, 8 + f.header_bytes + payload_bytes(&a), "{}", f.name);
        }
        let at = |n: &str| lay.iter().find(|x| x.0.name == n).map(|x| (x.1, x.2)).unwrap();
        // Offsets as the stock file's header gives them.
        assert_eq!(at("mtp_layers.0.attention.wk.qscale_weight"), (0, 98_304));
        assert_eq!(at("mtp_linear.qscale_weight"), (6_488_064, 8_847_360));
        assert_eq!(at("mtp_fc_3tap.weight"), (8_847_360, 65_470_464));
        assert_eq!(at("mtp_layers.0.attention.wo.weight"), (67_043_328, 92_209_152));
        assert_eq!(at("mtp_layers.0.shortcut_moe_pre_norm.weight"), (181_876_224, 181_882_368));
        assert_eq!(at("mtp_linear.weight"), (181_882_368, 219_631_104));
        assert_eq!(lay.last().unwrap().0.name, "mtp_norm_h.weight");
        assert_eq!(lay.last().unwrap().2, 219_649_536);
        let (f32s, bf16s): (Vec<_>, Vec<_>) = lay.iter().partition(|x| x.0.dtype == Dtype::F32);
        assert_eq!((f32s.len(), bf16s.len()), (7, 18));
        assert_eq!(f32s.iter().map(|x| x.0.bytes()).sum::<u64>(), 8_847_360);
    }

    #[test]
    fn a_header_is_checked_entry_by_entry_and_its_metadata_read() {
        let a = Eagle3Arch::tiny();
        let mut obj = serde_json::Map::new();
        for (t, b, e) in file_layout(&a) {
            obj.insert(t.name.clone(), serde_json::json!({"dtype": t.dtype.name(), "shape": t.shape, "data_offsets": [b, e]}));
        }
        obj.insert(
            "__metadata__".into(),
            serde_json::json!({"method": "eagle3_v7_3tap_hass_onpolicy", "n_taps": "3", "val_alpha": "[0.6439, 0.5748, 0.5426, 0.5186, 0.5034]", "val_E_L_K3": "2.3272", "val_E_L_K5": "2.6473", "val_E_L_K4": "2.5140"}),
        );
        let json = serde_json::to_vec(&serde_json::Value::Object(obj.clone())).unwrap();
        let h = parse_header(&json).unwrap();
        check_header(&a, &h).unwrap();
        let m = training_meta(&h);
        assert_eq!((m.method.as_str(), m.n_taps, m.val_alpha.len()), ("eagle3_v7_3tap_hass_onpolicy", 3, 5));
        assert_eq!(m.val_e_l, vec![(3, 2.3272), (4, 2.514), (5, 2.6473)]);
        // A wrong shape, a missing tensor, a moved range: each is an inventory error.
        let mut o = obj.clone();
        o["mtp_norm.weight"]["shape"] = serde_json::json!([a.d_model + 1]);
        assert!(check_header(&a, &parse_header(&serde_json::to_vec(&o).unwrap()).unwrap()).is_err());
        let mut o = obj.clone();
        o.remove("mtp_fc_3tap.weight");
        assert!(check_header(&a, &parse_header(&serde_json::to_vec(&o).unwrap()).unwrap()).is_err());
        let mut o = obj;
        o["mtp_norm_h.weight"]["data_offsets"] = serde_json::json!([0, 128]);
        assert!(check_header(&a, &parse_header(&serde_json::to_vec(&o).unwrap()).unwrap()).is_err());
    }

    /// With `SPARKPLUG_EAGLE3_HF_HEADERS` naming a directory holding `<file>.header.json` (the
    /// header JSON of each published file), checks the real headers; otherwise does nothing.
    #[test]
    fn the_real_headers_match_when_given() {
        let Some(dir) = std::env::var_os("SPARKPLUG_EAGLE3_HF_HEADERS") else { return };
        let a = Eagle3Arch::nemochonk_nano();
        for f in HF_FILES {
            let p = Path::new(&dir).join(f.name.replace(".safetensors", ".header.json"));
            let json = std::fs::read(&p).unwrap();
            assert_eq!(json.len() as u64, f.header_bytes, "{}", p.display());
            let h = parse_header(&json).unwrap();
            check_header(&a, &h).unwrap();
            let m = training_meta(&h);
            assert_eq!((m.n_taps, m.val_alpha.len()), (3, 5));
            assert!(m.val_e_l.iter().any(|&(k, _)| k == 3));
        }
    }
}

// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// Derived in part from spark.cu (https://github.com/andginja/spark.cu): the scales of its MXFP8 export.
// Copyright (c) 2026 André Ginja, MIT License; the full text is in NOTICE.

//! The Hugging Face drafter files, tensor by tensor (ADR-013 §2.2).
//!
//! `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` at revision `5d434e03…` holds two SafeTensors
//! files of 25 tensors each and **no `config.json`** (the API lists no such file): the
//! configuration is the tensor shapes, the `__metadata__` block and the engine's tap constant.
//! The stock file was downloaded and checked against its LFS SHA-256; the env-gated tests of
//! `tests/real_checkpoint.rs` read it.
//!
//! 24 of the 25 tensors replace tensors sparkplug's MTP block already has, under the names the
//! checkpoint uses (`mtp_*`, `mtp_layers.0.*`); `mtp_fc_3tap.weight` is new. This is how spark.cu
//! v7 loads the file too: `--eagle3-mtp` is an overlay, and a tensor the file holds replaces the
//! checkpoint's tensor of the same name (`load_linear`, `src/model.cu`). What the overlay does not
//! carry stays the checkpoint's: the routed experts, router biases, the DSA indexer and its norms,
//! the embedding and the head.
//!
//! **No vocabulary table.** The file has no `d2t` / `t2d` (EAGLE-3's reduced draft vocabulary), no
//! `lm_head` and no embedding: the drafter predicts over the target vocabulary through the trunk's
//! frozen head. In sparkplug that head is `MTP_DRAFT_HEAD` (the shortlisted rows of the INT4 head)
//! and its row → token map is `MTP_SHORTLIST_IDS`; the overlay changes neither. A file that does
//! carry such tensors is refused by name ([`check_header`]).
use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice};
use sparkplug_format::{finite, FormatError};

use crate::arch::Eagle3Arch;
use crate::sha256::Sha256;

pub const HF_REPO: &str = "andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap";
pub const HF_REVISION: &str = "5d434e0318b4f472a320b29fa1c497232aeb57e4";

/// One published file: name, size, header length, the LFS SHA-256 and the checkpoint it was trained against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfFile {
    pub name: &'static str,
    pub bytes: u64,
    pub header_bytes: u64,
    pub sha256: &'static str,
    pub base_model: &'static str,
}

/// The two drafters: trained against the stock checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
/// the one sparkplug serves) and against Blackfrost Research's derisked fine-tune of it. Same
/// tensors, same shapes; the headers differ only in their metadata strings. SHA-256 as the HF API
/// lists the LFS objects at [`HF_REVISION`]; the stock file's was recomputed on the download.
pub const HF_FILES: [HfFile; 2] = [
    HfFile {
        name: "eagle3_v7_stock_wild_full3600.safetensors",
        bytes: 219_652_592,
        header_bytes: 3_048,
        sha256: "1cb5049bc596777fc99827b242103cc43ede27d21d25e21868cd2f6cb067fbab",
        base_model: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    },
    HfFile {
        name: "eagle3_v7_blackfrost_wild_full3600.safetensors",
        bytes: 219_652_600,
        header_bytes: 3_056,
        sha256: "5dbb7cab400a011a824592e9ec9ceb9dcdd8d840360c017211fab59b9b5ed77e",
        base_model: "Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked",
    },
];

/// The published file with this SHA-256, if any.
pub fn known_file(sha256: &[u8; 32]) -> Option<&'static HfFile> {
    let hex = crate::sha256::hex(sha256);
    HF_FILES.iter().find(|f| f.sha256 == hex)
}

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

/// What a drafter file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrafterKind {
    /// The 3-tap EAGLE-3 drafter: the MTP block's 24 tensors and `mtp_fc_3tap.weight`.
    ThreeTap,
    /// A fine-tuned MTP block without the fusion (24 tensors): what the reference trainer exports
    /// from 1-tap data, and what spark.cu loads as a plain MTP drafter.
    Plain,
}

impl DrafterKind {
    pub fn name(self) -> &'static str {
        match self {
            DrafterKind::ThreeTap => "3-tap EAGLE-3",
            DrafterKind::Plain => "plain MTP",
        }
    }
}

/// The block's prefix in HF names.
pub const BLOCK: &str = "mtp_layers.0.";
/// The fusion matrix, the one tensor the checkpoint does not have.
pub const FC_3TAP: &str = "mtp_fc_3tap.weight";

/// The tensors of a drafter of `kind` for `a`, in name order.
pub fn hf_tensors_of(a: &Eagle3Arch, kind: DrafterKind) -> Vec<HfTensor> {
    let (d, q, hd, e, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.experts, a.expert.k_lat, a.shared_hidden);
    let t = |name: &str, dtype, shape: &[usize]| HfTensor { name: name.to_string(), dtype, shape: shape.to_vec() };
    let b = |name: &str| format!("{BLOCK}{name}");
    let mut v = vec![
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
    if kind == DrafterKind::ThreeTap {
        v.push(t(FC_3TAP, Dtype::Bf16, &[d, 3 * d]));
    }
    v.sort_by(|x, y| x.name.cmp(&y.name));
    v
}

/// The 25 tensors of the 3-tap drafter for `a`, in name order.
pub fn hf_tensors(a: &Eagle3Arch) -> Vec<HfTensor> {
    hf_tensors_of(a, DrafterKind::ThreeTap)
}

/// The payload order of the `safetensors` serializer: larger dtypes first, then names in byte
/// order; each tensor's `[begin, end)` in the payload.
pub fn file_layout_of(a: &Eagle3Arch, kind: DrafterKind) -> Vec<(HfTensor, u64, u64)> {
    let mut v = hf_tensors_of(a, kind);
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

/// [`file_layout_of`] for the 3-tap drafter: the published files' order.
pub fn file_layout(a: &Eagle3Arch) -> Vec<(HfTensor, u64, u64)> {
    file_layout_of(a, DrafterKind::ThreeTap)
}

/// Payload bytes of a 3-tap drafter file.
pub fn payload_bytes(a: &Eagle3Arch) -> u64 {
    payload_bytes_of(a, DrafterKind::ThreeTap)
}

pub fn payload_bytes_of(a: &Eagle3Arch, kind: DrafterKind) -> u64 {
    hf_tensors_of(a, kind).iter().map(|t| t.bytes()).sum()
}

/// The training record in a file's `__metadata__` (SafeTensors metadata values are strings).
/// Every key of the stock file is read; `raw` keeps them all for the artifact's provenance.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrainingMeta {
    pub method: String,
    pub version: String,
    /// The checkpoint the drafter was trained against, as the file names it.
    pub base_model: String,
    pub n_taps: u32,
    /// `use_3tap` (`"True"` / `"False"`), when present.
    pub use_3tap: Option<bool>,
    pub epoch: Option<u32>,
    pub opt_step: Option<u32>,
    /// Scheduled-sampling probability at the end of training.
    pub ss_prob: Option<f64>,
    /// Loss weights: top-16 KL, top-1 CE, cosine alignment.
    pub kl_weight: Option<f64>,
    pub ce_weight: Option<f64>,
    pub cos_weight: Option<f64>,
    /// HASS per-step loss weights (K = 5).
    pub step_weights: Vec<f64>,
    /// `val_alpha`, per draft position as the file reports it. Read as conditional or as
    /// unconditional rates, positions 2… do not reproduce the file's own `E[L]` (ADR-013 §2.2), so
    /// only position 1 is used.
    pub val_alpha: Vec<f64>,
    /// `(K, E[accepted length])` from the file, for the chain lengths it reports.
    pub val_e_l: Vec<(u32, f64)>,
    pub raw: Vec<(String, String)>,
}

impl TrainingMeta {
    /// Whether the record contradicts the tensors: a fusion matrix in a file that says it has no
    /// 3-tap fusion, or the reverse. A plain drafter is trained on one tap, and its file may say so. A file
    /// without metadata (a test's) contradicts nothing.
    pub fn check(&self, kind: DrafterKind) -> Result<(), HfError> {
        let three = kind == DrafterKind::ThreeTap;
        if self.use_3tap.is_some_and(|u| u != three) {
            return Err(HfError::Inventory(format!("metadata use_3tap = {:?}, but the file is a {} drafter", self.use_3tap, kind.name())));
        }
        match (self.n_taps, kind) {
            (0, _) | (3, DrafterKind::ThreeTap) | (1, DrafterKind::Plain) => Ok(()),
            (n, DrafterKind::ThreeTap) => Err(HfError::Inventory(format!("metadata n_taps = {n}, but mtp_fc_3tap.weight fuses 3 taps"))),
            (n, DrafterKind::Plain) => Err(HfError::Inventory(format!("metadata n_taps = {n}, but there is no mtp_fc_3tap.weight to fuse them"))),
        }
    }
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

/// A parsed header: entries `(name, dtype, shape, begin, end)` sorted by `begin`, and the metadata.
#[derive(Debug, Clone)]
pub struct Header {
    pub entries: Vec<(String, String, Vec<usize>, u64, u64)>,
    pub meta: serde_json::Map<String, serde_json::Value>,
}

/// Refuses JSON in which an object has two values for one key, as the format does: `serde_json` keeps the last of them
/// and does not tell, and another reader may keep the first. `json` has been parsed, so a string before a colon is a key.
fn check_keys(json: &[u8]) -> Result<(), HfError> {
    // The keys so far of every object that is open. An array has none.
    let mut open: Vec<HashSet<String>> = vec![];
    let mut at = 0;
    while at < json.len() {
        let begin = at;
        at += 1;
        match json[begin] {
            b'{' | b'[' => open.push(HashSet::new()),
            b'}' | b']' => drop(open.pop()),
            b'"' => {
                while at < json.len() && json[at] != b'"' {
                    at += if json[at] == b'\\' { 2 } else { 1 };
                }
                at += 1;
                if json.get(at..).is_some_and(|behind| behind.trim_ascii_start().starts_with(b":")) {
                    let key: String = serde_json::from_slice(&json[begin..at]).map_err(|e| HfError::Header(e.to_string()))?;
                    if let Some(key) = open.last_mut().and_then(|keys| keys.replace(key)) {
                        return Err(HfError::Header(format!("{key} is there twice")));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Parses the JSON of a SafeTensors header (the bytes after the 8-byte length).
pub fn parse_header(json: &[u8]) -> Result<Header, HfError> {
    let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| HfError::Header(e.to_string()))?;
    check_keys(json)?;
    let obj = v.as_object().ok_or_else(|| HfError::Header("not an object".into()))?;
    let mut entries = Vec::new();
    let mut meta = serde_json::Map::new();
    for (name, t) in obj {
        if name == "__metadata__" {
            let strings = t.as_object().filter(|m| m.values().all(|v| v.is_string()));
            meta = strings.ok_or_else(|| HfError::Header("__metadata__ is not a map from strings to strings".into()))?.clone();
            continue;
        }
        let bad = || HfError::Header(format!("malformed entry {name}"));
        let dtype = t["dtype"].as_str().ok_or_else(bad)?.to_string();
        let shape = t["shape"].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().map(|v| v as usize).ok_or_else(bad)).collect::<Result<Vec<_>, _>>()?;
        let offsets = t["data_offsets"].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().ok_or_else(bad)).collect::<Result<Vec<_>, _>>()?;
        let [b, e] = offsets[..] else { return Err(bad()) };
        entries.push((name.clone(), dtype, shape, b, e));
    }
    entries.sort_by_key(|e| (e.3, e.4));
    Ok(Header { entries, meta })
}

/// Why a tensor outside the inventory cannot be grafted, for the names a drafter file might
/// plausibly carry.
fn foreign(name: &str) -> Option<&'static str> {
    let has = |parts: &[&str]| name.split('.').any(|c| parts.contains(&c));
    if has(&["d2t", "t2d"]) {
        Some("a reduced draft vocabulary (d2t / t2d) is not supported: sparkplug's drafter predicts over the target vocabulary through the trunk's head, rows mapped by MTP_SHORTLIST_IDS")
    } else if has(&["lm_head", "output", "embed_tokens", "tok_embeddings", "embedding", "embeddings"]) {
        Some("the drafter shares the trunk's embedding and head (frozen); a file that carries its own is not this drafter")
    } else if name.starts_with(&format!("{BLOCK}attention.indexer.")) {
        Some("the DSA indexer of the drafter stays the checkpoint's; an indexer overlay is not supported")
    } else if name.starts_with(&format!("{BLOCK}experts.")) || name.starts_with(&format!("{BLOCK}router_biases")) {
        Some("the routed experts and router biases stay the checkpoint's; an overlay of them is not supported")
    } else {
        None
    }
}

/// Checks a header against the inventory of `a`: the 3-tap set (25 tensors) or the plain one (24),
/// each tensor present once with its dtype and shape, and the payload ranges valid SafeTensors
/// (each the tensor's size, contiguous from 0 with no hole or overlap). Returns the drafter's kind
/// and the payload length. The order of the payload is the serializer's business:
/// [`is_published_layout`] says whether it is the published one.
pub fn check_header(a: &Eagle3Arch, h: &Header) -> Result<(DrafterKind, u64), HfError> {
    let kind = if h.entries.iter().any(|e| e.0 == FC_3TAP) { DrafterKind::ThreeTap } else { DrafterKind::Plain };
    let want = hf_tensors_of(a, kind);
    for e in &h.entries {
        if !want.iter().any(|t| t.name == e.0) {
            let why = foreign(&e.0).unwrap_or("not a tensor of the drafter's MTP block");
            return Err(HfError::Inventory(format!("{}: {why}", e.0)));
        }
    }
    for t in &want {
        let mut it = h.entries.iter().filter(|e| e.0 == t.name);
        let Some((name, dtype, shape, _, _)) = it.next() else {
            return Err(HfError::Inventory(format!("no tensor {} (a {} drafter has {})", t.name, kind.name(), want.len())));
        };
        if it.next().is_some() {
            return Err(HfError::Inventory(format!("{name} appears twice")));
        }
        if dtype != t.dtype.name() || *shape != t.shape {
            return Err(HfError::Inventory(format!("{name}: {dtype} {shape:?}, expected {} {:?}", t.dtype.name(), t.shape)));
        }
    }
    let mut end = 0u64;
    for (name, dtype, shape, b, e) in &h.entries {
        let size = Dtype::parse(dtype).map_or(0, |d| d.size() as u64) * shape.iter().product::<usize>() as u64;
        if *b != end || e.checked_sub(*b) != Some(size) {
            return Err(HfError::Header(format!("{name}: data_offsets [{b}, {e}) where [{end}, {}) was expected (sizes, no hole, no overlap)", end + size)));
        }
        end = *e;
    }
    Ok((kind, end))
}

/// Whether the payload is in the published order ([`file_layout_of`]), offset for offset.
pub fn is_published_layout(a: &Eagle3Arch, h: &Header, kind: DrafterKind) -> bool {
    let want = file_layout_of(a, kind);
    h.entries.len() == want.len() && h.entries.iter().zip(&want).all(|(e, (t, b, end))| e.0 == t.name && (e.3, e.4) == (*b, *end))
}

fn floats(v: Option<&serde_json::Value>) -> Vec<f64> {
    v.and_then(|x| x.as_str()).and_then(|s| serde_json::from_str::<Vec<f64>>(s).ok()).unwrap_or_default()
}

/// The training record of a header's metadata.
pub fn training_meta(h: &Header) -> TrainingMeta {
    let s = |k: &str| h.meta.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let num = |k: &str| h.meta.get(k).and_then(|v| v.as_str()).and_then(|v| v.trim().parse::<f64>().ok());
    let int = |k: &str| h.meta.get(k).and_then(|v| v.as_str()).and_then(|v| v.trim().parse::<u32>().ok());
    let mut val_e_l: Vec<(u32, f64)> =
        h.meta.iter().filter_map(|(k, v)| Some((k.strip_prefix("val_E_L_K")?.parse().ok()?, v.as_str()?.parse().ok()?))).collect();
    val_e_l.sort_by_key(|x| x.0);
    let mut raw: Vec<(String, String)> = h.meta.iter().map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
    raw.sort();
    TrainingMeta {
        method: s("method"),
        version: s("version"),
        base_model: s("base_model"),
        n_taps: int("n_taps").unwrap_or(0),
        use_3tap: match s("use_3tap").as_str() {
            "True" | "true" | "1" => Some(true),
            "False" | "false" | "0" => Some(false),
            _ => None,
        },
        epoch: int("epoch"),
        opt_step: int("opt_step"),
        ss_prob: num("ss_prob"),
        kl_weight: num("kl_weight"),
        ce_weight: num("ce_weight"),
        cos_weight: num("cos_weight"),
        step_weights: floats(h.meta.get("step_weights")),
        val_alpha: floats(h.meta.get("val_alpha")),
        val_e_l,
        raw,
    }
}

/// The `qscale_weight` the reference exports for a group of 32 whose largest magnitude is `amax`
/// (spark.cu b4737c7, `tools/train_eagle3_mtp.py` `compute_mxfp8_qscale_f32`, "fresh upward
/// power-of-2"): from the FP32 bits of `amax · (1/448)`, the exponent rounded up unless the
/// mantissa is zero, capped at E8M0 254; 0 when that exponent is the E8M0 zero.
pub fn reference_qscale(amax: f32) -> f32 {
    let x = amax * (1.0f32 / 448.0);
    let bits = x.to_bits();
    let (exp, mant) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
    let round_up = mant != 0 && (exp != 0 || mant > 0x40_0000);
    let e8m0 = (exp + round_up as u32).min(254);
    if e8m0 == 0 {
        0.0
    } else {
        f32::from_bits(e8m0 << 23)
    }
}

/// One `qscale_weight` against its weight: how many scales are exact powers of two, how many equal
/// [`reference_qscale`] of their group, how many equal sparkplug's online MXFP8 scale
/// (`mxfp8::online_exponent`), and how many weights lie on the E4M3 grid of their scale.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QscaleCheck {
    pub name: String,
    pub scales: usize,
    pub pow2: usize,
    pub zero: usize,
    pub reference: usize,
    pub online: usize,
    pub weights: usize,
    pub on_grid: usize,
    /// Of the scales that are powers of two, the smallest and the largest exponent; the other way round if
    /// there are none.
    pub min_exp: i32,
    pub max_exp: i32,
}

impl QscaleCheck {
    /// Every scale a power of two, the reference's, and the online one.
    pub fn exact(&self) -> bool {
        self.pow2 == self.scales && self.reference == self.scales && self.online == self.scales
    }
}

/// Checks `qscale` (`[n, k/32]`, one scale per 32 consecutive weights of a row) against `w`
/// (`[n, k]`, row-major; `k` is a multiple of 32, so groups never straddle rows).
pub fn check_qscale(name: &str, w: &[f32], qscale: &[f32]) -> QscaleCheck {
    use sparkplug_core::numerics::on_e4m3_grid;
    use sparkplug_format::formats::mxfp8::{online_exponent, pow2_e8m0};
    assert_eq!(w.len(), qscale.len() * 32, "{name}: a scale for every 32 weights");
    let mut c = QscaleCheck { name: name.to_string(), scales: qscale.len(), weights: w.len(), min_exp: i32::MAX, max_exp: i32::MIN, ..Default::default() };
    for (g, &s) in w.chunks(32).zip(qscale) {
        let amax = g.iter().fold(0f32, |m, x| m.max(x.abs()));
        if s == 0.0 {
            c.zero += 1;
        }
        if let Some(e) = pow2_e8m0(s) {
            c.pow2 += 1;
            c.min_exp = c.min_exp.min(e as i32 - 127);
            c.max_exp = c.max_exp.max(e as i32 - 127);
            c.on_grid += g.iter().filter(|&&x| on_e4m3_grid(x / s)).count();
        }
        c.reference += (reference_qscale(amax).to_bits() == s.to_bits()) as usize;
        c.online += (f32::from_bits(((online_exponent(amax) + 127) as u32) << 23).to_bits() == s.to_bits()) as usize;
    }
    c
}

/// A drafter file opened for reading: its header checked against the architecture.
pub struct HfOverlay {
    file: File,
    path: PathBuf,
    bytes: u64,
    data_start: u64,
    header: Header,
    kind: DrafterKind,
    published: bool,
}

impl std::fmt::Debug for HfOverlay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfOverlay").field("path", &self.path).field("kind", &self.kind).field("tensors", &self.header.entries.len()).finish()
    }
}

impl HfOverlay {
    pub fn open(path: &Path, a: &Eagle3Arch) -> Result<HfOverlay, HfError> {
        a.check().map_err(HfError::Inventory)?;
        let io = |e: std::io::Error| HfError::Io(format!("{}: {e}", path.display()));
        let file = File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        if len < 8 {
            return Err(HfError::Header(format!("{}: {len} bytes is not a SafeTensors file", path.display())));
        }
        let mut lb = [0u8; 8];
        file.read_exact_at(&mut lb, 0).map_err(io)?;
        let n = u64::from_le_bytes(lb);
        if n > 1 << 20 || 8 + n > len {
            return Err(HfError::Header(format!("implausible header length {n}")));
        }
        let mut hb = vec![0u8; n as usize];
        file.read_exact_at(&mut hb, 8).map_err(io)?;
        let header = parse_header(&hb)?;
        let (kind, payload) = check_header(a, &header)?;
        if 8 + n + payload != len {
            return Err(HfError::Inventory(format!("file of {len} bytes, header and payload make {}", 8 + n + payload)));
        }
        training_meta(&header).check(kind)?;
        let published = is_published_layout(a, &header, kind);
        Ok(HfOverlay { file, path: path.to_path_buf(), bytes: len, data_start: 8 + n, header, kind, published })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file's length.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn kind(&self) -> DrafterKind {
        self.kind
    }

    /// Whether the payload is in the published files' order.
    pub fn is_published_layout(&self) -> bool {
        self.published
    }

    pub fn meta(&self) -> TrainingMeta {
        training_meta(&self.header)
    }

    /// The file's SHA-256 (reads the whole file): of the one that is open and that the tensors come from,
    /// whatever has its name by now.
    pub fn sha256(&self) -> Result<[u8; 32], HfError> {
        let mut digest = Sha256::new();
        let mut buf = vec![0u8; 8 << 20];
        let mut at = 0;
        while at < self.bytes {
            let n = (self.bytes - at).min(buf.len() as u64) as usize;
            self.file.read_exact_at(&mut buf[..n], at).map_err(|e| HfError::Io(format!("{}: {e}", self.path.display())))?;
            digest.update(&buf[..n]);
            at += n as u64;
        }
        Ok(digest.finalize())
    }

    /// A tensor's raw bytes.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, HfError> {
        let (_, _, _, b, e) = self.header.entries.iter().find(|x| x.0 == name).ok_or_else(|| HfError::Inventory(format!("no tensor {name}")))?;
        let mut buf = vec![0u8; (e - b) as usize];
        self.file.read_exact_at(&mut buf, self.data_start + b).map_err(|err| HfError::Io(format!("{name}: {err}")))?;
        Ok(buf)
    }

    /// A BF16 or F32 tensor as FP32.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, HfError> {
        let dtype = &self.header.entries.iter().find(|x| x.0 == name).ok_or_else(|| HfError::Inventory(format!("no tensor {name}")))?.1;
        let buf = self.read_bytes(name)?;
        Ok(match dtype.as_str() {
            "BF16" => bf16_slice_to_f32(&buf),
            _ => f32_slice(&buf),
        })
    }

    /// Refuses a file that holds a value that is not finite: as an INT4 code it is an ordinary number.
    pub fn check_finite(&self) -> Result<(), HfError> {
        for (name, dtype, shape, ..) in &self.header.entries {
            let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
            finite::check_source(name, dtype, &shape, 0, &self.read_bytes(name)?).map_err(|e| match e {
                FormatError::Inventory(m) => HfError::Inventory(m),
                other => HfError::Inventory(other.to_string()),
            })?;
        }
        Ok(())
    }

    /// [`check_qscale`] for every `qscale_weight` of the file, in name order.
    pub fn check_qscales(&self) -> Result<Vec<QscaleCheck>, HfError> {
        let mut out = Vec::new();
        for (name, ..) in self.header.entries.iter().filter(|e| e.0.ends_with(".qscale_weight")) {
            let w = self.read_f32(&name.replace(".qscale_weight", ".weight"))?;
            out.push(check_qscale(name, &w, &self.read_f32(name)?));
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_of(a: &Eagle3Arch, kind: DrafterKind) -> serde_json::Map<String, serde_json::Value> {
        let mut obj = serde_json::Map::new();
        for (t, b, e) in file_layout_of(a, kind) {
            obj.insert(t.name.clone(), serde_json::json!({"dtype": t.dtype.name(), "shape": t.shape, "data_offsets": [b, e]}));
        }
        obj
    }

    fn parse(o: &serde_json::Map<String, serde_json::Value>) -> Header {
        parse_header(&serde_json::to_vec(o).unwrap()).unwrap()
    }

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
        // The plain drafter is the same block without the fusion.
        assert_eq!(hf_tensors_of(&a, DrafterKind::Plain).len(), 24);
        assert_eq!(payload_bytes_of(&a, DrafterKind::Plain), 219_649_536 - 3072 * 9216 * 2);
    }

    #[test]
    fn a_header_is_checked_entry_by_entry_and_its_metadata_read() {
        let a = Eagle3Arch::tiny();
        let mut obj = header_of(&a, DrafterKind::ThreeTap);
        obj.insert(
            "__metadata__".into(),
            serde_json::json!({"method": "eagle3_v7_3tap_hass_onpolicy", "n_taps": "3", "use_3tap": "True", "version": "v7", "epoch": "3",
                "step_weights": "[1.0, 0.95, 0.9, 0.65, 0.45]", "kl_weight": "0.65",
                "val_alpha": "[0.6439, 0.5748, 0.5426, 0.5186, 0.5034]", "val_E_L_K3": "2.3272", "val_E_L_K5": "2.6473", "val_E_L_K4": "2.5140"}),
        );
        let h = parse(&obj);
        assert_eq!(check_header(&a, &h).unwrap(), (DrafterKind::ThreeTap, payload_bytes(&a)));
        assert!(is_published_layout(&a, &h, DrafterKind::ThreeTap));
        let m = training_meta(&h);
        assert_eq!((m.method.as_str(), m.n_taps, m.val_alpha.len()), ("eagle3_v7_3tap_hass_onpolicy", 3, 5));
        assert_eq!((m.use_3tap, m.epoch, m.kl_weight, m.step_weights.len()), (Some(true), Some(3), Some(0.65), 5));
        assert_eq!(m.val_e_l, vec![(3, 2.3272), (4, 2.514), (5, 2.6473)]);
        assert_eq!(m.raw.len(), 11);
        assert!(m.check(DrafterKind::ThreeTap).is_ok() && m.check(DrafterKind::Plain).is_err());
        // A wrong shape, a missing tensor, a moved range: each is an error.
        let mut o = obj.clone();
        o["mtp_norm.weight"]["shape"] = serde_json::json!([a.d_model + 1]);
        assert!(check_header(&a, &parse(&o)).is_err());
        let mut o = obj.clone();
        o.remove("mtp_norm.weight");
        assert!(matches!(check_header(&a, &parse(&o)), Err(HfError::Inventory(_))));
        let mut o = obj.clone();
        o["mtp_norm_h.weight"]["data_offsets"] = serde_json::json!([0, 128]);
        assert!(check_header(&a, &parse(&o)).is_err());
        // A range is two numbers.
        let [begin, end] = [0, 1].map(|i| obj["mtp_norm_h.weight"]["data_offsets"][i].clone());
        for range in [serde_json::json!([begin]), serde_json::json!([begin, end, end]), serde_json::json!([begin, "end"]), serde_json::json!(null)] {
            let mut o = obj.clone();
            o["mtp_norm_h.weight"]["data_offsets"] = range;
            let why = parse_header(&serde_json::to_vec(&o).unwrap()).unwrap_err();
            assert_eq!(why, HfError::Header("malformed entry mtp_norm_h.weight".into()));
        }
        // Another serializer's order is valid SafeTensors: accepted, but not the published layout.
        let mut o = obj.clone();
        let mut off = 0u64;
        for t in hf_tensors(&a) {
            o[&t.name]["data_offsets"] = serde_json::json!([off, off + t.bytes()]);
            off += t.bytes();
        }
        let h = parse(&o);
        assert_eq!(check_header(&a, &h).unwrap().0, DrafterKind::ThreeTap);
        assert!(!is_published_layout(&a, &h, DrafterKind::ThreeTap));
        // Without the fusion matrix the file is a plain MTP drafter.
        let h = parse(&header_of(&a, DrafterKind::Plain));
        assert_eq!(check_header(&a, &h).unwrap().0, DrafterKind::Plain);
    }

    /// One reader takes the first of the two and another the last. The format allows neither.
    #[test]
    fn a_header_that_says_something_twice_is_refused() {
        let a = Eagle3Arch::tiny();
        let json = serde_json::to_string(&header_of(&a, DrafterKind::ThreeTap)).unwrap();
        let (name, entry) = ("mtp_norm.weight", &header_of(&a, DrafterKind::ThreeTap)["mtp_norm.weight"]);
        // The entry once more, as it is or with its name spelled in another way, and what else a header may have twice.
        for (more, twice) in [
            (format!(r#""{name}":{entry}"#), name),
            (format!(r#""\u006dtp_norm.weight" : {entry}"#), name),
            (format!("\"mtp_norm\\u002eweight\"\n\t:{entry}"), name),
            (r#""other":{"dtype":"BF16","shape":[4],"dtype":"F32","data_offsets":[0,8]}"#.into(), "dtype"),
            (r#""__metadata__":{"n_taps":"3"},"__metadata__":{}"#.into(), "__metadata__"),
            (r#""__metadata__":{"n_taps":"3","n_taps":"1"}"#.into(), "n_taps"),
        ] {
            let header = json.replacen('{', &format!("{{{more},"), 1);
            assert_eq!(parse_header(header.as_bytes()).unwrap_err(), HfError::Header(format!("{twice} is there twice")), "{more}");
        }
        // Strings that are no keys, keys of other objects, and brackets, colons and quotes inside of strings.
        let odd = r#"{"n_taps": "3", "a": "a", "b": "n_taps", "{": "}", "c\"": "\"c\": {", "c": "\\", "d\\": ":", "d": "d\\"}"#;
        let header = parse_header(json.replacen('{', &format!("{{\"__metadata__\": {odd},"), 1).as_bytes()).unwrap();
        assert_eq!((header.entries.len(), header.meta.len()), (25, 8));
        assert_eq!((header.meta["c\""].as_str(), header.meta["d\\"].as_str()), (Some("\"c\": {"), Some(":")));
        assert_eq!(check_keys(br#"[{"a": 1}, {"a": [{"a": 2}, "a"], "b": {"a": 3, "b": 4}}]"#), Ok(()));
        assert!(check_keys(br#"[{"a": 1}, {"a": [{"b": 2}, "a", {"b": 1, "c": 3, "b": 1}]}]"#).is_err());
        // What is no JSON was refused before. It is no reason to read beyond the end.
        for cut in ["{\"a", "{\"a\\", "{\"a\"", "}}", "\"a\":1"] {
            assert_eq!(check_keys(cut.as_bytes()), Ok(()), "{cut}");
        }
    }

    /// `safetensors` does not open such a file. Read as one without metadata, it would contradict nothing.
    #[test]
    fn metadata_that_is_no_map_of_strings_is_refused() {
        let a = Eagle3Arch::tiny();
        let mut header = header_of(&a, DrafterKind::ThreeTap);
        let mut parsed = |meta: serde_json::Value| {
            header.insert("__metadata__".into(), meta);
            parse_header(&serde_json::to_vec(&header).unwrap())
        };
        assert_eq!(parsed(serde_json::json!({})).unwrap().meta.len(), 0);
        assert_eq!(parsed(serde_json::json!({"n_taps": "3"})).unwrap().meta.len(), 1);
        for meta in [
            serde_json::json!(null),
            serde_json::json!("n_taps"),
            serde_json::json!(["n_taps", "3"]),
            serde_json::json!({"method": "v7", "n_taps": 3}),
            serde_json::json!({"use_3tap": true}),
            serde_json::json!({"val_alpha": [0.6]}),
            serde_json::json!({"base_model": null}),
        ] {
            assert_eq!(parsed(meta.clone()).unwrap_err(), HfError::Header("__metadata__ is not a map from strings to strings".into()), "{meta}");
        }
    }

    /// A fusion matrix that got lost leaves a drafter that opens as a plain one, but was trained on other inputs.
    #[test]
    fn a_record_of_other_taps_than_the_file_fuses_is_refused() {
        // What the file says, and whether a 3-tap drafter's and a plain one's may.
        for (n_taps, use_3tap, three, plain) in [
            (None, None, true, true),
            (Some("3"), Some("True"), true, false),
            (Some("1"), Some("False"), false, true),
            (Some("3"), None, true, false),
            (Some("1"), None, false, true),
            (None, Some("True"), true, false),
            (None, Some("False"), false, true),
            (Some("2"), None, false, false),
            (Some("4"), None, false, false),
            (Some("3"), Some("False"), false, false),
            (Some("1"), Some("True"), false, false),
        ] {
            let meta = [("n_taps", n_taps), ("use_3tap", use_3tap)].into_iter().filter_map(|(k, v)| Some((k.to_string(), v?.into()))).collect();
            let record = training_meta(&Header { entries: vec![], meta });
            for (kind, fits) in [(DrafterKind::ThreeTap, three), (DrafterKind::Plain, plain)] {
                assert_eq!(record.check(kind).is_ok(), fits, "n_taps {n_taps:?}, use_3tap {use_3tap:?}, {kind:?}");
            }
        }
    }

    #[test]
    fn a_damaged_file_is_refused_wherever_it_ends() {
        let a = Eagle3Arch::tiny();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("eagle3.safetensors");
        let whole = crate::fixture::safetensors(&a, DrafterKind::ThreeTap, &crate::fixture::drafter(&a, DrafterKind::ThreeTap, 1), &[]);
        let open = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            HfOverlay::open(&path, &a)
        };
        assert!(open(&whole).is_ok());
        let header = 8 + u64::from_le_bytes(whole[..8].try_into().unwrap()) as usize;
        // In the length, in the header, right behind it, and in the last tensor.
        for end in [0, 7, 8, 9, header - 9, header - 1, header, header + 1, whole.len() - 1] {
            let why = open(&whole[..end]).unwrap_err();
            assert!(matches!(why, HfError::Header(_) | HfError::Inventory(_)), "{end} bytes: {why}");
        }
        assert!(matches!(open(&[&whole[..], &[0]].concat()), Err(HfError::Inventory(_))), "one byte more");
        // A length that no file of this size has, up to the one that wraps around.
        for n in [0, whole.len() as u64 - 7, 1 << 20, 1 << 40, u64::MAX - 7, u64::MAX] {
            let mut bad = whole.clone();
            bad[..8].copy_from_slice(&n.to_le_bytes());
            assert!(matches!(open(&bad), Err(HfError::Header(_))), "a header of {n} bytes");
        }
        // Dimensions that nothing has are the caller's, and no reason to go down with them.
        for d_model in [0, usize::MAX / 2] {
            let bad = HfOverlay::open(&path, &Eagle3Arch { d_model, ..a.clone() }).unwrap_err();
            assert_eq!(bad, HfError::Inventory(format!("d_model is {d_model}")));
        }
    }

    #[test]
    #[should_panic(expected = "x.qscale_weight: a scale for every 32 weights")]
    fn scales_of_other_weights_are_a_mistake() {
        check_qscale("x.qscale_weight", &[1.0; 65], &[1.0; 2]);
    }

    #[test]
    fn a_vocabulary_table_or_a_head_in_the_file_is_refused_by_name() {
        let a = Eagle3Arch::tiny();
        let size = payload_bytes(&a);
        for (name, dtype, shape, why) in [
            ("d2t", "I64", vec![32usize], "d2t / t2d"),
            ("t2d", "BOOL", vec![96], "d2t / t2d"),
            ("lm_head.weight", "BF16", vec![32, 64], "head"),
            ("mtp_layers.0.attention.indexer.wk.weight", "BF16", vec![16, 64], "indexer"),
            ("mtp_layers.0.experts.0.w1.weight", "U8", vec![128, 32], "routed experts"),
            ("mtp_extra.weight", "BF16", vec![4], "not a tensor"),
        ] {
            let mut o = header_of(&a, DrafterKind::ThreeTap);
            o.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [size, size + 8]}));
            match check_header(&a, &parse(&o)) {
                Err(HfError::Inventory(m)) => assert!(m.starts_with(name) && m.contains(why), "{m}"),
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_reference_qscale_is_the_upward_power_of_two_of_amax_over_448() {
        use sparkplug_format::formats::mxfp8::online_exponent;
        assert_eq!(reference_qscale(448.0), 1.0);
        assert_eq!(reference_qscale(448.5), 2.0);
        assert_eq!(reference_qscale(224.0), 0.5);
        assert_eq!(reference_qscale(1.0), 2f32.powi(-8), "1/448 lies in (2^-9, 2^-8]");
        assert_eq!(reference_qscale(0.0), 0.0, "an all-zero group gets the E8M0 zero");
        // It is sparkplug's online scale wherever that is not clamped, BF16 boundaries included
        // (amax = 1.75·2^m makes amax/448 an exact power of two).
        for m in -100..100 {
            for mant in 0..128u32 {
                let amax = f32::from_bits(((m + 127) as u32) << 23 | mant << 16);
                assert_eq!(reference_qscale(amax), 2f32.powi(online_exponent(amax)), "amax {amax:e}");
            }
        }
        // A group checked against its scale.
        let w: Vec<f32> = (0..64).map(|i| (i as f32 - 30.0) / 64.0).collect();
        let s = [reference_qscale(30.0 / 64.0), reference_qscale(33.0 / 64.0)];
        let c = check_qscale("x.qscale_weight", &w, &s);
        assert!(c.exact() && c.zero == 0 && c.weights == 64, "{c:?}");
        let c = check_qscale("x.qscale_weight", &w, &[s[0] * 2.0, 0.3]);
        assert_eq!((c.pow2, c.reference, c.online), (1, 0, 0));
    }

    /// With `SPARKPLUG_EAGLE3_HF_HEADERS` naming a directory holding `<file>.header.json` (the
    /// header JSON of each published file), checks the real headers; otherwise does nothing.
    #[test]
    fn the_real_headers_match_when_given() {
        let Some(dir) = std::env::var_os("SPARKPLUG_EAGLE3_HF_HEADERS") else {
            return eprintln!("skipped: SPARKPLUG_EAGLE3_HF_HEADERS names no directory with the published headers");
        };
        let a = Eagle3Arch::nemochonk_nano();
        for f in HF_FILES {
            let p = Path::new(&dir).join(f.name.replace(".safetensors", ".header.json"));
            let json = std::fs::read(&p).unwrap();
            assert_eq!(json.len() as u64, f.header_bytes, "{}", p.display());
            let h = parse_header(&json).unwrap();
            assert_eq!(check_header(&a, &h).unwrap(), (DrafterKind::ThreeTap, payload_bytes(&a)));
            assert!(is_published_layout(&a, &h, DrafterKind::ThreeTap));
            let m = training_meta(&h);
            assert_eq!((m.n_taps, m.val_alpha.len(), m.use_3tap), (3, 5, Some(true)));
            assert!(m.val_e_l.iter().any(|&(k, _)| k == 3));
        }
    }
}

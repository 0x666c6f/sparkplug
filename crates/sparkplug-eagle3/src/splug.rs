//! The drafter in a `.splug` artifact (ADR-013 §2.4): which HF tensor becomes which sparkplug
//! tensor in which format, the conversion (the converter's own quantizers), and the loader.
//!
//! The overlay replaces the MTP block's tensors in place — same names, roles, layer 40, shapes and
//! formats as `convert/inventory.rs` writes them — and adds two roles: `MTP_FC_3TAP` (0x0075,
//! `[d, 3·d]`, INT4G32_T16 like `MTP_EAGLE`) and `MTP_TAPS` (0x0076, RAW_U32 `[3]`). An artifact
//! without `MTP_TAPS` is a plain MTP drafter; one with it is a 3-tap drafter whose trunk captures
//! the listed layers.
//!
//! `fc_3tap` is INT4 by default, as spark.cu v7 loads it (`load_linear(…, opts_.quant_mtp)`, INT4
//! in the `v7-lossless` profile); [`FcFormat`] also offers MXFP8 (online scales) and BF16 for
//! accuracy experiments. The other ten tensors keep the converter's formats: a graft replaces them
//! in place ([`crate::graft`]).
use sparkplug_core::layouts::{int4_decode, mxfp4_expert_decode, mxfp8_decode, ExpertGeom};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_format::formats::{int4, mxfp8};
use sparkplug_format::image::desc;

use crate::arch::Eagle3Arch;
use crate::forward::{BlockWeights, DrafterWeights, Expert, Indexer, Mat};
use crate::inventory::{hf_tensors_of, DrafterKind, BLOCK, FC_3TAP};

/// `TensorDesc.flags` bit 0.
pub const LOSSLESS_FROM_SOURCE: u32 = 1;

/// How one sparkplug tensor is produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Store {
    /// The HF BF16 values (lossless).
    RawBf16,
    /// INT4, groups of 32, asymmetric with MSE clipping (the converter's `int4::quantize`).
    Int4,
    /// MXFP8 with the HF `qscale_weight` exponents (power-of-two scales, checked).
    Mxfp8Scaled,
    /// MXFP8 with online exponents (the converter's `mxfp8::online`).
    Mxfp8Online,
    /// RAW_U32 from the architecture (the tap list).
    Taps,
}

impl Store {
    pub fn format(self) -> TensorFormat {
        match self {
            Store::RawBf16 => TensorFormat::RawBf16,
            Store::Int4 => TensorFormat::Int4G32T16,
            Store::Mxfp8Scaled | Store::Mxfp8Online => TensorFormat::Mxfp8T16,
            Store::Taps => TensorFormat::RawU32,
        }
    }
}

/// Which formats the conversion writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// What the converter writes for the MTP block today; `fc_3tap` as [`FcFormat`] says (INT4,
    /// like `MTP_EAGLE`, by default).
    Production,
    /// Every matrix RAW_BF16: the HF values exactly — the loader's parity reference.
    Bf16,
}

/// The format of `MTP_FC_3TAP` in a production artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FcFormat {
    /// INT4G32_T16, MSE-clipped asymmetric groups of 32: spark.cu v7's `quant_mtp` for this matrix.
    #[default]
    Int4,
    /// MXFP8_T16 with online exponents (the file has no `qscale_weight` for it).
    Mxfp8,
    /// RAW_BF16: the trained values exactly, 56.6 MB instead of 16.4 MB at NemoChonk-Nano's size.
    Bf16,
}

impl FcFormat {
    pub fn parse(s: &str) -> Option<FcFormat> {
        match s {
            "int4" => Some(FcFormat::Int4),
            "mxfp8" => Some(FcFormat::Mxfp8),
            "bf16" => Some(FcFormat::Bf16),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            FcFormat::Int4 => "int4",
            FcFormat::Mxfp8 => "mxfp8",
            FcFormat::Bf16 => "bf16",
        }
    }
    fn store(self) -> Store {
        match self {
            FcFormat::Int4 => Store::Int4,
            FcFormat::Mxfp8 => Store::Mxfp8Online,
            FcFormat::Bf16 => Store::RawBf16,
        }
    }
}

/// Everything that decides the overlay's tensors: precision, `fc_3tap`'s format, and the kind of
/// drafter (a plain one has neither `fc_3tap` nor the tap list).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Formats {
    pub precision: Precision,
    pub fc: FcFormat,
    pub kind: DrafterKind,
}

impl Formats {
    /// The 3-tap drafter at precision `p`, `fc_3tap` in INT4.
    pub fn new(p: Precision) -> Formats {
        Formats { precision: p, fc: FcFormat::Int4, kind: DrafterKind::ThreeTap }
    }
}

/// One sparkplug tensor of the overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct Planned {
    pub name: &'static str,
    pub role: TensorRole,
    pub store: Store,
    pub shape: Vec<usize>,
    /// HF tensors, stacked by rows in this order.
    pub sources: Vec<String>,
    /// HF `qscale_weight` tensors, for `Store::Mxfp8Scaled`.
    pub scales: Vec<String>,
}

impl Planned {
    /// Bytes in the artifact (WEIGHT_FORMAT.md §6).
    pub fn bytes(&self) -> u64 {
        let n = self.shape[0] as u64;
        let k = self.shape.get(1).copied().unwrap_or(1) as u64;
        match self.store {
            Store::RawBf16 => self.shape.iter().product::<usize>() as u64 * 2,
            Store::Taps => self.shape[0] as u64 * 4,
            Store::Int4 => n / 16 * sparkplug_core::layouts::int4_stride(k),
            Store::Mxfp8Scaled | Store::Mxfp8Online => n / 16 * sparkplug_core::layouts::mxfp8_stride(k),
        }
    }

    /// The descriptor the conversion writes at `layer`: everything but `offset`, `section_index`,
    /// `crc32c` and the `LOSSLESS_FROM_SOURCE` flag, with the strides and sub-offsets the
    /// converter gives the same format and shape (`convert/inventory.rs`).
    pub fn desc(&self, layer: u16) -> TensorDesc {
        let shape: Vec<u32> = self.shape.iter().map(|&s| s as u32).collect();
        let mut d = desc(self.name, self.role as u16, layer, self.store.format() as u16, &shape, self.bytes());
        let k = self.shape.get(1).copied().unwrap_or(1) as u64;
        match self.store {
            Store::RawBf16 => d.stride_bytes = (*self.shape.last().unwrap() * 2) as u64,
            Store::Taps => d.stride_bytes = (self.shape[0] * 4) as u64,
            Store::Int4 => tiled(&mut d, sparkplug_core::layouts::int4_stride(k), int4::sub_offsets(k)),
            Store::Mxfp8Scaled | Store::Mxfp8Online => tiled(&mut d, sparkplug_core::layouts::mxfp8_stride(k), mxfp8::sub_offsets(k)),
        }
        d
    }
}

fn hf(name: &str) -> String {
    format!("{BLOCK}{name}")
}

/// The 3-tap overlay's tensors for `a` at precision `p` ([`plan_with`], `fc_3tap` in INT4).
pub fn plan(a: &Eagle3Arch, p: Precision) -> Vec<Planned> {
    plan_with(a, Formats::new(p))
}

/// The overlay's tensors for `a`, in the order the converter writes the MTP section, then
/// `fc_3tap` and the tap list for a 3-tap drafter.
pub fn plan_with(a: &Eagle3Arch, f: Formats) -> Vec<Planned> {
    let p = f.precision;
    let (d, q, hd, e, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.experts, a.expert.k_lat, a.shared_hidden);
    let m = |s: Store| if p == Precision::Bf16 { Store::RawBf16 } else { s };
    let t =
        |name, role, store, shape: &[usize], sources: Vec<String>, scales: Vec<String>| Planned { name, role, store, shape: shape.to_vec(), sources, scales };
    let qs = |names: &[&str]| if p == Precision::Bf16 { vec![] } else { names.iter().map(|n| hf(&format!("attention.{n}.qscale_weight"))).collect() };
    let mut v = vec![
        t(
            "mtp.norms",
            TensorRole::MtpNorms,
            Store::RawBf16,
            &[6, d],
            vec![
                "mtp_norm_e.weight".into(),
                "mtp_norm_h.weight".into(),
                hf("attention_norm.weight"),
                hf("ffn_norm.weight"),
                hf("shortcut_moe_pre_norm.weight"),
                "mtp_norm.weight".into(),
            ],
            vec![],
        ),
        t("mtp.eagle", TensorRole::MtpEagle, m(Store::Int4), &[d, 2 * d], vec!["mtp_linear.weight".into()], vec![]),
        t(
            "mtp.dsa.qkv_proj",
            TensorRole::DsaQkv,
            m(Store::Mxfp8Scaled),
            &[q + 2 * hd, d],
            vec![hf("attention.wq.weight"), hf("attention.wk.weight"), hf("attention.wv.weight")],
            qs(&["wq", "wk", "wv"]),
        ),
        t("mtp.dsa.o_proj", TensorRole::DsaOproj, m(Store::Mxfp8Scaled), &[d, q], vec![hf("attention.wo.weight")], qs(&["wo"])),
        t("mtp.moe.gate", TensorRole::MoeGate, Store::RawBf16, &[e, d], vec![hf("gate.weight")], vec![]),
        t("mtp.moe.latent_down", TensorRole::MoeLatentDown, m(Store::Mxfp8Online), &[lat, d], vec![hf("routed_expert_down_proj.weight")], vec![]),
        t("mtp.moe.latent_norm", TensorRole::MoeLatentNorm, Store::RawBf16, &[lat], vec![hf("routed_expert_norm.weight")], vec![]),
        t("mtp.moe.latent_up", TensorRole::MoeLatentUp, m(Store::Mxfp8Online), &[d, lat], vec![hf("routed_expert_up_proj.weight")], vec![]),
        t("mtp.moe.shared.w1", TensorRole::MoeSharedW1, m(Store::Int4), &[sh, d], vec![hf("shared_experts.w1.weight")], vec![]),
        t("mtp.moe.shared.w2", TensorRole::MoeSharedW2, m(Store::Int4), &[d, sh], vec![hf("shared_experts.w2.weight")], vec![]),
    ];
    if f.kind == DrafterKind::ThreeTap {
        v.push(t("mtp.eagle3.fc_3tap", TensorRole::MtpFc3Tap, m(f.fc.store()), &[d, 3 * d], vec![FC_3TAP.into()], vec![]));
        v.push(t("mtp.eagle3.taps", TensorRole::MtpTaps, Store::Taps, &[3], vec![], vec![]));
    }
    v
}

/// HF tensors the 3-tap plan at precision `p` does not store ([`unused_with`]).
pub fn unused(a: &Eagle3Arch, p: Precision) -> Vec<String> {
    unused_with(a, Formats::new(p))
}

/// HF tensors the plan does not store: the FP8 scales of matrices sparkplug stores in INT4 (they
/// are checked to be powers of two, then dropped — the converter quantizes from the BF16 values).
pub fn unused_with(a: &Eagle3Arch, f: Formats) -> Vec<String> {
    let used: Vec<String> = plan_with(a, f).into_iter().flat_map(|t| t.sources.into_iter().chain(t.scales)).collect();
    hf_tensors_of(a, f.kind).into_iter().map(|t| t.name).filter(|n| !used.contains(n)).collect()
}

/// Errors of conversion, loading and replay.
#[derive(Debug, Clone, PartialEq)]
pub enum DrafterError {
    Missing(String),
    Shape(String),
    Format(String),
    Taps(String),
    /// Reading the source failed.
    Io(String),
}

impl std::fmt::Display for DrafterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DrafterError::Missing(s) => write!(f, "missing: {s}"),
            DrafterError::Shape(s) => write!(f, "shape: {s}"),
            DrafterError::Format(s) => write!(f, "format: {s}"),
            DrafterError::Taps(s) => write!(f, "taps: {s}"),
            DrafterError::Io(s) => write!(f, "I/O: {s}"),
        }
    }
}

impl std::error::Error for DrafterError {}

/// Where the HF values come from: a file ([`crate::inventory::HfOverlay`]) or a test's map.
pub trait HfSource {
    /// The tensor's values; `Ok(None)` if the source has no tensor of that name.
    fn read_f32(&self, name: &str) -> Result<Option<Vec<f32>>, DrafterError>;
}

impl HfSource for crate::inventory::HfOverlay {
    fn read_f32(&self, name: &str) -> Result<Option<Vec<f32>>, DrafterError> {
        if !self.header().entries.iter().any(|e| e.0 == name) {
            return Ok(None);
        }
        crate::inventory::HfOverlay::read_f32(self, name).map(Some).map_err(|e| DrafterError::Io(e.to_string()))
    }
}

impl HfSource for std::collections::HashMap<String, Vec<f32>> {
    fn read_f32(&self, name: &str) -> Result<Option<Vec<f32>>, DrafterError> {
        Ok(self.get(name).cloned())
    }
}

/// A tensor's values in FP32 as the plan stores it, from FP32 HF values: what decoding the
/// artifact's bytes gives back (the reference the loader is compared with).
#[derive(Debug, Clone)]
pub struct Converted {
    pub desc: TensorDesc,
    pub bytes: Vec<u8>,
    /// For tiled formats: the max |stored − source| (0 for raw tensors and lossless MXFP8).
    pub max_abs_err: f32,
}

fn tiled(d: &mut TensorDesc, stride: u64, so: [u64; 4]) {
    d.stride_bytes = stride;
    d.sub_offsets = so;
    d.group = 32;
    d.tile_rows = 16;
}

/// Converts the 3-tap overlay at precision `p`, `fc_3tap` in INT4 ([`convert_with`]).
pub fn convert(a: &Eagle3Arch, p: Precision, src: &dyn HfSource) -> Result<Vec<Converted>, DrafterError> {
    convert_with(a, Formats::new(p), src)
}

/// Converts the overlay. Every HF tensor of the drafter's inventory must be present with its
/// shape; the scales of `unused` tensors must be powers of two (what the HF card says they are).
/// Each descriptor carries the CRC32C of its bytes. Quantization runs on the current rayon pool.
pub fn convert_with(a: &Eagle3Arch, f: Formats, src: &dyn HfSource) -> Result<Vec<Converted>, DrafterError> {
    let inv = hf_tensors_of(a, f.kind);
    let get = |name: &str| -> Result<Vec<f32>, DrafterError> {
        let t = inv.iter().find(|t| t.name == name).ok_or_else(|| DrafterError::Missing(format!("{name} is not in the inventory")))?;
        let v = src.read_f32(name)?.ok_or_else(|| DrafterError::Missing(name.into()))?;
        if v.len() != t.shape.iter().product::<usize>() {
            return Err(DrafterError::Shape(format!("{name}: {} values for {:?}", v.len(), t.shape)));
        }
        Ok(v)
    };
    for name in unused_with(a, f) {
        let v = get(&name)?;
        if name.ends_with(".qscale_weight") && v.iter().any(|&s| mxfp8::pow2_e8m0(s).is_none()) {
            return Err(DrafterError::Format(format!("{name}: a scale is not a power of two")));
        }
    }
    let layer = a.mtp_layer();
    let mut out = Vec::new();
    for t in plan_with(a, f) {
        let mut d = t.desc(layer);
        let (n, k) = (t.shape[0], t.shape.get(1).copied().unwrap_or(1));
        let mut w = Vec::new();
        for s in &t.sources {
            w.extend(get(s)?);
        }
        let (bytes, err) = match t.store {
            Store::RawBf16 => (f32_to_bf16_bytes(&w), 0.0),
            Store::Taps => (a.taps.iter().flat_map(|&l| (l as u32).to_le_bytes()).collect(), 0.0),
            Store::Int4 => {
                let m = int4::quantize(&w, n, k);
                let bytes = int4::pack(&m);
                let g = int4_decode(&bytes, n, k).dense();
                (bytes, g.iter().zip(&w).fold(0f32, |e, (x, y)| e.max((x - y).abs())))
            }
            Store::Mxfp8Scaled => {
                let mut s = Vec::new();
                for name in &t.scales {
                    s.extend(get(name)?);
                }
                let m = mxfp8::from_checkpoint(&w, &s, n, k).map_err(|e| DrafterError::Format(format!("{}: {e}", t.name)))?;
                (mxfp8::pack(&m), m.max_abs_err)
            }
            Store::Mxfp8Online => {
                let m = mxfp8::online(&w, n, k);
                (mxfp8::pack(&m), m.max_abs_err)
            }
        };
        if bytes.len() as u64 != d.bytes {
            return Err(DrafterError::Shape(format!("{}: {} bytes, planned {}", t.name, bytes.len(), d.bytes)));
        }
        if err == 0.0 {
            d.flags |= LOSSLESS_FROM_SOURCE;
        }
        d.crc32c = sparkplug_format::checksum::crc32c(&bytes);
        out.push(Converted { desc: d, bytes, max_abs_err: err });
    }
    Ok(out)
}

fn view<'a>(s: &'a dyn WeightStore, role: TensorRole, layer: u16) -> Result<TensorView<'a>, DrafterError> {
    let l = if layer == LAYER_GLOBAL { None } else { Some(layer) };
    s.tensor(role, l).map_err(|_| DrafterError::Missing(format!("{role:?} at layer {layer:#x}")))
}

fn shape_of(v: &TensorView) -> Vec<usize> {
    v.desc.shape[..v.desc.rank as usize].iter().map(|&x| x as usize).collect()
}

/// A dense-linear tensor `[n, k]` (RAW_BF16, INT4G32_T16 or MXFP8_T16) as a [`Mat`].
pub fn matrix(v: &TensorView, n: usize, k: usize) -> Result<Mat, DrafterError> {
    if shape_of(v) != [n, k] {
        return Err(DrafterError::Shape(format!("{}: {:?}, expected [{n}, {k}]", v.desc.name, shape_of(v))));
    }
    match v.desc.format() {
        Some(TensorFormat::RawBf16) => Ok(Mat::dense(n, k, bf16_slice_to_f32(v.host))),
        Some(TensorFormat::Int4G32T16) => Ok(Mat::Group(int4_decode(v.host, n, k))),
        Some(TensorFormat::Mxfp8T16) => Ok(Mat::Group(mxfp8_decode(v.host, n, k))),
        f => Err(DrafterError::Format(format!("{}: {f:?} is not a dense linear format", v.desc.name))),
    }
}

fn vector(v: &TensorView, len: usize, format: TensorFormat) -> Result<Vec<f32>, DrafterError> {
    if v.desc.format() != Some(format) || v.desc.shape[..v.desc.rank as usize].iter().map(|&x| x as usize).product::<usize>() != len {
        return Err(DrafterError::Shape(format!("{}: expected {len} values in {}", v.desc.name, format.name())));
    }
    Ok(match format {
        TensorFormat::RawF32 => f32_slice(v.host),
        _ => bf16_slice_to_f32(v.host),
    })
}

/// The routed experts of the drafter's block, `MXFP4` or `MXFP4_S2` (checked record by record).
pub fn experts(v: &TensorView, a: &Eagle3Arch) -> Result<Vec<Expert>, DrafterError> {
    let g: ExpertGeom = a.expert;
    if shape_of(v) != [a.experts, g.n_mid, g.k_lat] {
        return Err(DrafterError::Shape(format!("{}: {:?}", v.desc.name, shape_of(v))));
    }
    match v.desc.format() {
        Some(TensorFormat::Mxfp4) => {
            let stride = g.mxfp4_sub_offsets().1 as usize;
            Ok(v.host.chunks(stride).map(|r| mxfp4_expert_decode(r, g)).map(|(w1, w2)| Expert { w1, w2 }).collect())
        }
        Some(TensorFormat::Mxfp4S2) => {
            let lay = sparkplug_mxfp4s2::validate_desc(v.desc).map_err(|e| DrafterError::Format(e.to_string()))?;
            let mut out = Vec::new();
            for r in v.host.chunks(lay.record_bytes as usize) {
                sparkplug_mxfp4s2::verify_record(&lay, r).map_err(|e| DrafterError::Format(e.to_string()))?;
                let (w1, w2) = sparkplug_mxfp4s2::expert_decode(&lay, r);
                out.push(Expert { w1, w2 });
            }
            Ok(out)
        }
        f => Err(DrafterError::Format(format!("{}: {f:?} experts", v.desc.name))),
    }
}

/// The tap list an artifact declares, if any.
pub fn taps(s: &dyn WeightStore, a: &Eagle3Arch) -> Result<Option<[u16; 3]>, DrafterError> {
    let Ok(v) = s.tensor(TensorRole::MtpTaps, Some(a.mtp_layer())) else { return Ok(None) };
    if v.desc.format() != Some(TensorFormat::RawU32) || v.host.len() != 12 {
        return Err(DrafterError::Taps(format!("{}: expected RAW_U32 [3]", v.desc.name)));
    }
    let t: Vec<u32> = v.host.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let t = [t[0], t[1], t[2]].map(|x| x as u16);
    let mut b = a.clone();
    b.taps = t;
    b.check_taps().map_err(DrafterError::Taps)?;
    Ok(Some(t))
}

/// The draft head's row → token map: RAW_U32, strictly increasing (the artifact rule `verify`
/// checks), every id a token of the vocabulary.
pub fn shortlist_ids(v: &TensorView, vocab: usize) -> Result<Vec<u32>, DrafterError> {
    if v.desc.format() != Some(TensorFormat::RawU32) || v.host.len() % 4 != 0 {
        return Err(DrafterError::Format(format!("{}: expected RAW_U32", v.desc.name)));
    }
    let ids: Vec<u32> = v.host.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if ids.windows(2).any(|w| w[0] >= w[1]) || ids.last().is_some_and(|&x| x as usize >= vocab) {
        return Err(DrafterError::Format(format!("{}: the ids are not strictly increasing tokens below {vocab}", v.desc.name)));
    }
    Ok(ids)
}

/// Loads the drafter: the block at layer `a.mtp_layer()`, the embedding, and the draft head
/// (`MTP_DRAFT_HEAD` + `MTP_SHORTLIST_IDS`, else the full `HEAD_INT4`). A 3-tap drafter must
/// declare the taps `a` says the trunk captures.
pub fn load(s: &dyn WeightStore, a: &Eagle3Arch) -> Result<DrafterWeights, DrafterError> {
    let l = a.mtp_layer();
    let (d, q, hd) = (a.d_model, a.dsa_q(), a.head_dim);
    let fc_3tap = match taps(s, a)? {
        None => None,
        Some(t) if t != a.taps => return Err(DrafterError::Taps(format!("the artifact taps layers {t:?}; the trunk captures {:?}", a.taps))),
        Some(_) => Some(matrix(&view(s, TensorRole::MtpFc3Tap, l)?, d, 3 * d)?),
    };
    let norms = vector(&view(s, TensorRole::MtpNorms, l)?, 6 * d, TensorFormat::RawBf16)?;
    let row = |i: usize| norms[i * d..(i + 1) * d].to_vec();
    let lat = a.expert.k_lat;
    let (ih, idim) = (a.idx_heads, a.idx_dim);
    // A row of weights and one of biases, the queries' input before the keys.
    let ln = vector(&view(s, TensorRole::MtpIdxNorms, l)?, 2 * (d + idim), TensorFormat::RawBf16)?;
    let ln = |at: usize, len: usize| [at, d + idim + at].map(|i| ln[i..i + len].to_vec());
    let indexer = Indexer {
        wq: matrix(&view(s, TensorRole::DsaIdxWq, l)?, ih * idim, d)?,
        wk_wp: vector(&view(s, TensorRole::DsaIdxWkWp, l)?, (idim + ih) * d, TensorFormat::RawBf16)?,
        q_norm: ln(0, d),
        k_norm: ln(d, idim),
    };
    let block = BlockWeights {
        norm_e: row(0),
        norm_h: row(1),
        attn_norm: row(2),
        ffn_norm: row(3),
        shortcut_norm: row(4),
        out_norm: row(5),
        eagle: matrix(&view(s, TensorRole::MtpEagle, l)?, d, 2 * d)?,
        qkv: matrix(&view(s, TensorRole::DsaQkv, l)?, q + 2 * hd, d)?,
        indexer,
        o_proj: matrix(&view(s, TensorRole::DsaOproj, l)?, d, q)?,
        gate: matrix(&view(s, TensorRole::MoeGate, l)?, a.experts, d)?,
        router_bias: vector(&view(s, TensorRole::MoeRouterBias, l)?, a.experts, TensorFormat::RawF32)?,
        latent_down: matrix(&view(s, TensorRole::MoeLatentDown, l)?, lat, d)?,
        latent_norm: vector(&view(s, TensorRole::MoeLatentNorm, l)?, lat, TensorFormat::RawBf16)?,
        latent_up: matrix(&view(s, TensorRole::MoeLatentUp, l)?, d, lat)?,
        experts: experts(&view(s, TensorRole::MoeExperts, l)?, a)?,
        shared_w1: matrix(&view(s, TensorRole::MoeSharedW1, l)?, a.shared_hidden, d)?,
        shared_w2: matrix(&view(s, TensorRole::MoeSharedW2, l)?, d, a.shared_hidden)?,
    };
    let embed = vector(&view(s, TensorRole::EmbedTok, LAYER_GLOBAL)?, a.vocab * d, TensorFormat::RawBf16)?;
    let (head, head_ids) = match s.tensor(TensorRole::MtpDraftHead, Some(l)) {
        Ok(h) => {
            let ids = view(s, TensorRole::MtpShortlistIds, l)?;
            let ids = shortlist_ids(&ids, a.vocab)?;
            (matrix(&h, ids.len(), d)?, Some(ids))
        }
        Err(_) => (matrix(&view(s, TensorRole::HeadInt4, LAYER_GLOBAL)?, a.vocab, d)?, None),
    };
    Ok(DrafterWeights { arch: a.clone(), fc_3tap, block, embed, head, head_ids })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_covers_the_inventory_and_matches_the_converter_s_mtp_section() {
        let a = Eagle3Arch::nemochonk_nano();
        let p = plan(&a, Precision::Production);
        // Sizes as WEIGHT_FORMAT.md §10.2 lists the MTP section, plus the two new tensors.
        let size = |n: &str| p.iter().find(|t| t.name == n).unwrap().bytes();
        assert_eq!(size("mtp.norms"), 36_864);
        assert_eq!(size("mtp.eagle"), 10_911_744);
        assert_eq!(size("mtp.dsa.qkv_proj"), 14_598_144);
        assert_eq!(size("mtp.dsa.o_proj"), 12_976_128);
        assert_eq!(size("mtp.moe.gate"), 3_145_728);
        assert_eq!(size("mtp.moe.latent_down"), 2_433_024);
        assert_eq!(size("mtp.moe.latent_norm"), 1_536);
        assert_eq!(size("mtp.moe.latent_up"), 2_433_024);
        assert_eq!(size("mtp.moe.shared.w1"), 7_274_496);
        assert_eq!(size("mtp.moe.shared.w2"), 7_274_496);
        assert_eq!(size("mtp.eagle3.fc_3tap"), 16_367_616);
        assert_eq!(size("mtp.eagle3.taps"), 12);
        // 22 of the 25 HF tensors are stored; the three dropped are FP8 scales of INT4 targets.
        assert_eq!(
            unused(&a, Precision::Production),
            vec!["mtp_layers.0.shared_experts.w1.qscale_weight", "mtp_layers.0.shared_experts.w2.qscale_weight", "mtp_linear.qscale_weight"]
        );
        assert_eq!(unused(&a, Precision::Bf16).len(), 7, "the BF16 plan stores no scale");
        let sources: usize = p.iter().map(|t| t.sources.len() + t.scales.len()).sum();
        assert_eq!(sources + 3, 25);
    }
}

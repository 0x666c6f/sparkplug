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
use sparkplug_core::error::WeightError;
use sparkplug_core::layouts::{int4_decode, int4_stride, mxfp4_expert_decode, mxfp8_decode, mxfp8_stride, GroupMatrix};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_format::formats::{first_non_finite, int4, mxfp8, not_finite};
use sparkplug_format::image::desc;
use sparkplug_format::FormatError;

use crate::arch::Eagle3Arch;
use crate::forward::{BlockWeights, DrafterWeights, Expert, Indexer, Mat};
use crate::inventory::{hf_tensors_of, reference_qscale, DrafterKind, HfTensor, BLOCK, FC_3TAP};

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
            Store::Int4 => n / 16 * int4_stride(k),
            Store::Mxfp8Scaled | Store::Mxfp8Online => n / 16 * mxfp8_stride(k),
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
            Store::Int4 => tiled(&mut d, int4_stride(k), int4::sub_offsets(k)),
            Store::Mxfp8Scaled | Store::Mxfp8Online => tiled(&mut d, mxfp8_stride(k), mxfp8::sub_offsets(k)),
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

/// A tensor of the plan as the artifact stores it, from FP32 HF values: what the loader decodes.
#[derive(Debug, Clone)]
pub struct Converted {
    pub desc: TensorDesc,
    pub bytes: Vec<u8>,
    /// The largest |stored − source|. The descriptor says [`LOSSLESS_FROM_SOURCE`] if it is 0.
    pub max_abs_err: f32,
}

/// The tiles of both tiled formats (WEIGHT_FORMAT.md §6.2).
const TILE_ROWS: u32 = 16;
const GROUP: u32 = 32;

fn tiled(d: &mut TensorDesc, stride: u64, so: [u64; 4]) {
    d.stride_bytes = stride;
    d.sub_offsets = so;
    d.group = GROUP;
    d.tile_rows = TILE_ROWS;
}

/// Whether a matrix `[n, k]` fills whole tiles. The packers and the decoders skip what is beyond the last one.
fn fills_tiles(n: usize, k: usize) -> bool {
    n % TILE_ROWS as usize == 0 && k % GROUP as usize == 0
}

/// The plan of a drafter that an artifact can hold: its dimensions make sense, its tiled matrices fill their
/// tiles, and the taps that a 3-tap drafter declares are some that the fusion can read.
pub(crate) fn checked_plan(a: &Eagle3Arch, f: Formats) -> Result<Vec<Planned>, DrafterError> {
    a.check().map_err(DrafterError::Shape)?;
    if f.kind == DrafterKind::ThreeTap {
        a.check_taps().map_err(DrafterError::Taps)?;
    }
    let plan = plan_with(a, f);
    match plan.iter().find(|t| t.store.format().is_tiled() && !fills_tiles(t.shape[0], t.shape[1])) {
        Some(t) => Err(DrafterError::Shape(format!(
            "{}: {:?} does not fill {} tiles of {TILE_ROWS} rows by {GROUP} columns",
            t.name,
            t.shape,
            t.store.format().name()
        ))),
        None => Ok(plan),
    }
}

/// The HF tensors of a drafter as a conversion reads them.
struct Source<'a> {
    inventory: Vec<HfTensor>,
    values: &'a dyn HfSource,
}

impl Source<'_> {
    /// A tensor of the inventory: it is there, has its shape, and only finite values, as a code would make a
    /// number of any other.
    fn read(&self, name: &str) -> Result<Vec<f32>, DrafterError> {
        let t = self.inventory.iter().find(|t| t.name == name).ok_or_else(|| DrafterError::Missing(format!("{name} is not in the inventory")))?;
        let v = self.values.read_f32(name)?.ok_or_else(|| DrafterError::Missing(name.into()))?;
        if v.len() != t.shape.iter().product::<usize>() {
            return Err(DrafterError::Shape(format!("{name}: {} values for {:?}", v.len(), t.shape)));
        }
        if let Some(i) = first_non_finite(&v) {
            let shape: Vec<u64> = t.shape.iter().map(|&n| n as u64).collect();
            return Err(DrafterError::Format(not_finite(name, &shape, i, v[i])));
        }
        Ok(v)
    }

    /// Tensors stacked by rows.
    fn stacked(&self, names: &[String]) -> Result<Vec<f32>, DrafterError> {
        let mut all = Vec::new();
        for name in names {
            all.extend(self.read(name)?);
        }
        Ok(all)
    }
}

/// The largest |stored − source|, NaN if one of them is.
fn largest_error(stored: &[f32], source: &[f32]) -> f32 {
    stored.iter().zip(source).map(|(x, y)| (x - y).abs()).fold(0.0, |max, e| if e > max || e.is_nan() { e } else { max })
}

fn convert_tensor(a: &Eagle3Arch, t: &Planned, src: &Source) -> Result<Converted, DrafterError> {
    let refused = |e: FormatError| DrafterError::Format(format!("{}: {e}", t.name));
    let (n, k) = (t.shape[0], t.shape.get(1).copied().unwrap_or(1));
    let w = src.stacked(&t.sources)?;
    let (bytes, max_abs_err) = match t.store {
        Store::RawBf16 => {
            let bytes = f32_to_bf16_bytes(&w);
            let err = largest_error(&bf16_slice_to_f32(&bytes), &w);
            (bytes, err)
        }
        Store::Taps => (a.taps.iter().flat_map(|&l| u32::from(l).to_le_bytes()).collect(), 0.0),
        Store::Int4 => {
            let bytes = int4::pack(&int4::try_quantize(&w, n, k).map_err(refused)?);
            let err = largest_error(&int4_decode(&bytes, n, k).dense(), &w);
            (bytes, err)
        }
        Store::Mxfp8Scaled => {
            let mut scales = src.stacked(&t.scales)?;
            for (s, group) in scales.iter_mut().zip(w.chunks(GROUP as usize)) {
                // The exporter's formula gives a group of zeros the scale 0, which E8M0 does not have.
                let amax = group.iter().fold(0f32, |m, x| m.max(x.abs()));
                if *s == 0.0 && reference_qscale(amax) == 0.0 {
                    *s = 2f32.powi(mxfp8::online_exponent(amax));
                }
            }
            let m = mxfp8::from_checkpoint(&w, &scales, n, k).map_err(refused)?;
            (mxfp8::pack(&m), m.max_abs_err)
        }
        Store::Mxfp8Online => {
            let m = mxfp8::try_online(&w, n, k).map_err(refused)?;
            (mxfp8::pack(&m), m.max_abs_err)
        }
    };
    let mut desc = t.desc(a.mtp_layer());
    if bytes.len() as u64 != desc.bytes {
        return Err(DrafterError::Shape(format!("{}: {} bytes, planned {}", t.name, bytes.len(), desc.bytes)));
    }
    if !max_abs_err.is_finite() {
        return Err(DrafterError::Format(format!("{}: a weight is too large for {}", t.name, t.store.format().name())));
    }
    if max_abs_err == 0.0 {
        desc.flags |= LOSSLESS_FROM_SOURCE;
    }
    desc.crc32c = sparkplug_format::checksum::crc32c(&bytes);
    Ok(Converted { desc, bytes, max_abs_err })
}

/// Checks the drafter and the scales that the plan drops, then converts the tensors of `which` stores.
fn convert_where(a: &Eagle3Arch, f: Formats, values: &dyn HfSource, which: impl Fn(Store) -> bool) -> Result<Vec<Converted>, DrafterError> {
    let plan = checked_plan(a, f)?;
    let src = Source { inventory: hf_tensors_of(a, f.kind), values };
    for name in unused_with(a, f) {
        let v = src.read(&name)?;
        if name.ends_with(".qscale_weight") && v.iter().any(|&s| s != 0.0 && mxfp8::pow2_e8m0(s).is_none()) {
            return Err(DrafterError::Format(format!("{name}: a scale is not a power of two")));
        }
    }
    plan.iter().filter(|t| which(t.store)).map(|t| convert_tensor(a, t, &src)).collect()
}

/// Converts the 3-tap overlay at precision `p`, `fc_3tap` in INT4 ([`convert_with`]).
pub fn convert(a: &Eagle3Arch, p: Precision, src: &dyn HfSource) -> Result<Vec<Converted>, DrafterError> {
    convert_with(a, Formats::new(p), src)
}

/// Converts the overlay. Every HF tensor of the drafter's inventory must be present with its shape and finite
/// values; the scales of `unused` tensors must be powers of two (what the HF card says they are), or the 0 that
/// the exporter gives to zeros. Each descriptor carries the CRC32C of its bytes. Quantization runs on the
/// current rayon pool.
pub fn convert_with(a: &Eagle3Arch, f: Formats, src: &dyn HfSource) -> Result<Vec<Converted>, DrafterError> {
    convert_where(a, f, src, |_| true)
}

/// What [`convert_with`] has against the scales of a drafter: it converts only what is stored with them.
pub(crate) fn check_scales(a: &Eagle3Arch, f: Formats, src: &dyn HfSource) -> Result<(), DrafterError> {
    convert_where(a, f, src, |store| store == Store::Mxfp8Scaled).map(|_| ())
}

/// The artifact's tensor for `role`, if it has one. A tensor that does not read is there.
fn find<'a>(s: &'a dyn WeightStore, role: TensorRole, layer: u16) -> Result<Option<TensorView<'a>>, DrafterError> {
    match s.tensor(role, (layer != LAYER_GLOBAL).then_some(layer)) {
        Ok(v) => Ok(Some(v)),
        Err(WeightError::Missing { .. }) => Ok(None),
        Err(e) => Err(DrafterError::Format(format!("{role:?} at layer {layer:#x}: {e}"))),
    }
}

fn view<'a>(s: &'a dyn WeightStore, role: TensorRole, layer: u16) -> Result<TensorView<'a>, DrafterError> {
    find(s, role, layer)?.ok_or_else(|| DrafterError::Missing(format!("{role:?} at layer {layer:#x}")))
}

fn shape_of(v: &TensorView) -> Vec<usize> {
    v.desc.dims().iter().map(|&x| x as usize).collect()
}

/// The tensor's bytes, which have to be `n` times `each`, as its shape and format make them: opening an
/// artifact does not compare the two for a raw tensor.
fn sized<'a>(v: &TensorView<'a>, n: usize, each: u64) -> Result<&'a [u8], DrafterError> {
    let bytes = n as u128 * u128::from(each);
    if v.host.len() as u128 != bytes {
        return Err(DrafterError::Shape(format!("{}: {} bytes to read, {:?} makes {bytes}", v.desc.name, v.host.len(), v.desc.dims())));
    }
    Ok(v.host)
}

/// A dense-linear tensor `[n, k]` (RAW_BF16, INT4G32_T16 or MXFP8_T16) as a [`Mat`].
pub fn matrix(v: &TensorView, n: usize, k: usize) -> Result<Mat, DrafterError> {
    let d = v.desc;
    if shape_of(v) != [n, k] {
        return Err(DrafterError::Shape(format!("{}: {:?}, expected [{n}, {k}]", d.name, d.dims())));
    }
    type Decode = fn(&[u8], usize, usize) -> GroupMatrix;
    let (stride, decode): (u64, Decode) = match d.format() {
        Some(TensorFormat::RawBf16) => return Ok(Mat::dense(n, k, bf16_slice_to_f32(sized(v, n, 2 * k as u64)?))),
        Some(TensorFormat::Int4G32T16) => (int4_stride(k as u64), int4_decode),
        Some(TensorFormat::Mxfp8T16) => (mxfp8_stride(k as u64), mxfp8_decode),
        f => return Err(DrafterError::Format(format!("{}: {f:?} is not a dense linear format", d.name))),
    };
    if !fills_tiles(n, k) || (d.tile_rows, d.group, d.stride_bytes) != (TILE_ROWS, GROUP, stride) {
        return Err(DrafterError::Format(format!(
            "{}: [{n}, {k}] in tiles of {} rows, groups of {} and {} bytes, expected {TILE_ROWS}, {GROUP} and {stride}",
            d.name, d.tile_rows, d.group, d.stride_bytes
        )));
    }
    Ok(Mat::Group(decode(sized(v, n / TILE_ROWS as usize, stride)?, n, k)))
}

fn vector(v: &TensorView, len: usize, format: TensorFormat) -> Result<Vec<f32>, DrafterError> {
    if v.desc.format() != Some(format) || shape_of(v).into_iter().map(|n| n as u128).product::<u128>() != len as u128 {
        return Err(DrafterError::Shape(format!("{}: {:?} in {:?}, expected {len} values in {}", v.desc.name, v.desc.dims(), v.desc.format(), format.name())));
    }
    Ok(match format {
        TensorFormat::RawF32 => f32_slice(sized(v, len, 4)?),
        _ => bf16_slice_to_f32(sized(v, len, 2)?),
    })
}

/// The routed experts of the drafter's block, `MXFP4` or `MXFP4_S2` (checked record by record).
pub fn experts(v: &TensorView, a: &Eagle3Arch) -> Result<Vec<Expert>, DrafterError> {
    let (d, g) = (v.desc, a.expert);
    if shape_of(v) != [a.experts, g.n_mid, g.k_lat] {
        return Err(DrafterError::Shape(format!("{}: {:?}, expected [{}, {}, {}]", d.name, d.dims(), a.experts, g.n_mid, g.k_lat)));
    }
    match d.format() {
        Some(TensorFormat::Mxfp4) => {
            let record = g.mxfp4_sub_offsets().1;
            if g.n_mid % 32 != 0 || g.k_lat % 32 != 0 || d.stride_bytes != record {
                return Err(DrafterError::Format(format!("{}: records of {} bytes for [{}, {}], expected {record}", d.name, d.stride_bytes, g.n_mid, g.k_lat)));
            }
            let records = sized(v, a.experts, record)?.chunks(record as usize);
            Ok(records.map(|r| mxfp4_expert_decode(r, g)).map(|(w1, w2)| Expert { w1, w2 }).collect())
        }
        Some(TensorFormat::Mxfp4S2) => {
            let refused = |e: FormatError| DrafterError::Format(format!("{}: {e}", d.name));
            let lay = sparkplug_mxfp4s2::validate_desc(d).map_err(refused)?;
            let mut out = Vec::new();
            for r in sized(v, a.experts, lay.record_bytes)?.chunks(lay.record_bytes as usize) {
                sparkplug_mxfp4s2::verify_record(&lay, r).map_err(refused)?;
                let (w1, w2) = sparkplug_mxfp4s2::expert_decode(&lay, r);
                out.push(Expert { w1, w2 });
            }
            Ok(out)
        }
        f => Err(DrafterError::Format(format!("{}: {f:?} experts", d.name))),
    }
}

/// A list of RAW_U32: a tensor of rank 1 that is as long as it says.
fn list(v: &TensorView) -> Option<Vec<u32>> {
    let d = v.desc;
    let ok = d.format() == Some(TensorFormat::RawU32) && d.rank == 1 && v.host.len() as u64 == 4 * u64::from(d.shape[0]);
    ok.then(|| v.host.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// The tap list an artifact declares, if any.
pub fn taps(s: &dyn WeightStore, a: &Eagle3Arch) -> Result<Option<[u16; 3]>, DrafterError> {
    let Some(v) = find(s, TensorRole::MtpTaps, a.mtp_layer())? else { return Ok(None) };
    let refused = |why: String| DrafterError::Taps(format!("{}: {why}", v.desc.name));
    let layers = list(&v).and_then(|t| <[u32; 3]>::try_from(t).ok()).ok_or_else(|| refused("expected RAW_U32 [3]".into()))?;
    let [Ok(first), Ok(second), Ok(last)] = layers.map(u16::try_from) else {
        return Err(refused(format!("{layers:?} are not layers of a trunk")));
    };
    let taps = [first, second, last];
    Eagle3Arch { taps, ..a.clone() }.check_taps().map_err(refused)?;
    Ok(Some(taps))
}

/// The draft head's row → token map: RAW_U32, strictly increasing (the artifact rule `verify`
/// checks), every id a token of the vocabulary, and at least one.
pub fn shortlist_ids(v: &TensorView, vocab: usize) -> Result<Vec<u32>, DrafterError> {
    let refused = |why: String| DrafterError::Format(format!("{}: {why}", v.desc.name));
    let ids = list(v).filter(|ids| !ids.is_empty()).ok_or_else(|| refused("expected a list of tokens in RAW_U32".into()))?;
    if ids.windows(2).any(|w| w[0] >= w[1]) || ids.last().is_some_and(|&x| x as usize >= vocab) {
        return Err(refused(format!("the ids are not strictly increasing tokens below {vocab}")));
    }
    Ok(ids)
}

/// Loads the drafter: the block at layer `a.mtp_layer()`, the embedding, and the draft head
/// (`MTP_DRAFT_HEAD` + `MTP_SHORTLIST_IDS`, else the full `HEAD_INT4`). A 3-tap drafter must
/// declare the taps `a` says the trunk captures. Half of a pair, the fusion and its taps or the draft head
/// and its shortlist, is refused, as the engine refuses it.
pub fn load(s: &dyn WeightStore, a: &Eagle3Arch) -> Result<DrafterWeights, DrafterError> {
    a.check().map_err(DrafterError::Shape)?;
    let l = a.mtp_layer();
    let (d, q, hd) = (a.d_model, a.dsa_q(), a.head_dim);
    let missing = |role: TensorRole, of: &str| DrafterError::Missing(format!("{role:?} at layer {l:#x}, which {of} is nothing without"));
    let fc_3tap = match (find(s, TensorRole::MtpFc3Tap, l)?, taps(s, a)?) {
        (None, None) => None,
        (Some(fc), Some(t)) if t == a.taps => Some(matrix(&fc, d, 3 * d)?),
        (Some(_), Some(t)) => return Err(DrafterError::Taps(format!("the artifact taps layers {t:?}; the trunk captures {:?}", a.taps))),
        (Some(fc), None) => return Err(missing(TensorRole::MtpTaps, &fc.desc.name)),
        (None, Some(_)) => return Err(missing(TensorRole::MtpFc3Tap, "the list of taps")),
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
    let (head, head_ids) = match (find(s, TensorRole::MtpDraftHead, l)?, find(s, TensorRole::MtpShortlistIds, l)?) {
        (None, None) => (matrix(&view(s, TensorRole::HeadInt4, LAYER_GLOBAL)?, a.vocab, d)?, None),
        (Some(head), Some(ids)) => {
            let ids = shortlist_ids(&ids, a.vocab)?;
            (matrix(&head, ids.len(), d)?, Some(ids))
        }
        (Some(head), None) => return Err(missing(TensorRole::MtpShortlistIds, &head.desc.name)),
        (None, Some(ids)) => return Err(missing(TensorRole::MtpDraftHead, &ids.desc.name)),
    };
    Ok(DrafterWeights { arch: a.clone(), fc_3tap, block, embed, head, head_ids })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::fixture;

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

    /// Every format that a 3-tap drafter is stored in.
    fn formats() -> [Formats; 4] {
        let three = Formats::new(Precision::Production);
        [three, Formats { fc: FcFormat::Mxfp8, ..three }, Formats { fc: FcFormat::Bf16, ..three }, Formats::new(Precision::Bf16)]
    }

    #[test]
    fn a_value_that_is_not_finite_is_not_converted_into_any_format() {
        let a = Eagle3Arch::tiny();
        let values = fixture::drafter(&a, DrafterKind::ThreeTap, 1);
        for f in formats() {
            assert_eq!(convert_with(&a, f, &values).unwrap().len(), 12);
            for name in values.keys() {
                for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut bad = values.clone();
                    *bad.get_mut(name).unwrap().last_mut().unwrap() = v;
                    let why = convert_with(&a, f, &bad).map(|_| ()).expect_err(name);
                    assert!(matches!(&why, DrafterError::Format(m) if m.contains(name.as_str())), "{name}, {v}: {why}");
                }
            }
        }
    }

    #[test]
    fn a_matrix_that_does_not_fill_its_tiles_is_refused() {
        // The latent projections are [k_lat, d] and [d, k_lat], in tiles of 16 rows and groups of 32 columns: 72 is a
        // multiple of neither, and with 80 columns the last 16 would be nowhere.
        for k_lat in [72, 80] {
            let mut a = Eagle3Arch::tiny();
            a.expert.k_lat = k_lat;
            let values = fixture::drafter(&a, DrafterKind::ThreeTap, 1);
            let why = convert(&a, Precision::Production, &values).map(|_| ()).expect_err("a matrix in tiles");
            assert!(matches!(&why, DrafterError::Shape(m) if m.contains("mtp.moe.latent_")), "{why}");
            assert!(convert(&a, Precision::Bf16, &values).is_ok(), "raw tensors have no tiles");
        }
    }

    /// A scale goes with 32 values, so a record of other experts has no room for the last ones.
    #[test]
    fn experts_that_are_no_multiple_of_32_have_no_records() {
        use sparkplug_core::layouts::ExpertGeom;
        for (expert, fits) in
            [(ExpertGeom { n_mid: 128, k_lat: 64 }, true), (ExpertGeom { n_mid: 144, k_lat: 64 }, false), (ExpertGeom { n_mid: 128, k_lat: 80 }, false)]
        {
            let a = Eagle3Arch { expert, ..Eagle3Arch::tiny() };
            let (sub_offsets, record) = expert.mxfp4_sub_offsets();
            let shape = [a.experts as u32, expert.n_mid as u32, expert.k_lat as u32];
            let bytes = vec![0; a.experts * record as usize];
            let mut d = desc("mtp.moe.experts", TensorRole::MoeExperts as u16, a.mtp_layer(), TensorFormat::Mxfp4 as u16, &shape, bytes.len() as u64);
            (d.stride_bytes, d.sub_offsets) = (record, sub_offsets);
            let got = experts(&TensorView { desc: &d, host: &bytes, device_addr: 0 }, &a);
            assert_eq!(got.is_ok(), fits, "{expert:?}");
            assert!(got.map_or_else(|why| matches!(why, DrafterError::Format(_)), |all| all.len() == a.experts), "{expert:?}");
        }
    }

    #[test]
    fn a_drafter_with_dimensions_that_none_has_is_not_converted() {
        let a = Eagle3Arch { top_k: 9, ..Eagle3Arch::tiny() };
        for kind in [DrafterKind::ThreeTap, DrafterKind::Plain] {
            let got = convert_with(&a, Formats { kind, ..formats()[0] }, &fixture::drafter(&a, kind, 1)).map(|_| ());
            assert_eq!(got, Err(DrafterError::Shape("top_k is 9 of 8 experts".into())));
        }
    }

    #[test]
    fn a_3_tap_drafter_is_not_converted_without_taps_that_the_fusion_reads() {
        for taps in [[0; 3], [3, 1, 5], [1, 7, 5]] {
            let a = Eagle3Arch { taps, ..Eagle3Arch::tiny() };
            for kind in [DrafterKind::ThreeTap, DrafterKind::Plain] {
                let got = convert_with(&a, Formats { kind, ..formats()[0] }, &fixture::drafter(&a, kind, 1)).map(|_| ());
                assert_eq!(matches!(got, Err(DrafterError::Taps(_))), kind == DrafterKind::ThreeTap, "{taps:?}, {kind:?}: {got:?}");
            }
        }
    }

    #[test]
    fn only_what_is_stored_as_it_was_is_called_lossless() {
        let a = Eagle3Arch::tiny();
        let mut values = fixture::drafter(&a, DrafterKind::ThreeTap, 1);
        let gate = |values: &HashMap<String, Vec<f32>>| {
            let all = convert(&a, Precision::Production, values).unwrap();
            let c = all.into_iter().find(|c| c.desc.name == "mtp.moe.gate").unwrap();
            (c.desc.flags & LOSSLESS_FROM_SOURCE != 0, c.max_abs_err)
        };
        assert_eq!(gate(&values), (true, 0.0));
        // More than the 8 bits that BF16 has for it.
        values.get_mut("mtp_layers.0.gate.weight").unwrap()[5] = 1.0 + 1.0 / 1024.0;
        assert_eq!(gate(&values), (false, 1.0 / 1024.0));
    }

    /// What the loader reads of a converted matrix or vector.
    fn read_back(c: &Converted) -> Vec<f32> {
        let v = TensorView { desc: &c.desc, host: &c.bytes, device_addr: 0 };
        match shape_of(&v)[..] {
            [n, k] => match matrix(&v, n, k).unwrap() {
                Mat::Dense { w, .. } => w,
                Mat::Group(g) => g.dense(),
            },
            [n] => vector(&v, n, TensorFormat::RawBf16).unwrap(),
            _ => panic!("{:?}", c.desc),
        }
    }

    /// The scales that the exporter writes for the weights as they are now.
    fn rescale(values: &mut HashMap<String, Vec<f32>>) {
        let names: Vec<String> = values.keys().filter(|name| name.ends_with(".qscale_weight")).cloned().collect();
        for name in names {
            let weights = values[&name.replace(".qscale_weight", ".weight")].chunks(32);
            let scales = weights.map(|w| reference_qscale(w.iter().fold(0f32, |m, x| m.max(x.abs())))).collect();
            values.insert(name, scales);
        }
    }

    /// Whatever the weights are, from the least that BF16 has for them on, what the conversion says it lost is what
    /// the loader finds missing.
    #[test]
    fn a_conversion_is_as_far_off_as_it_says() {
        use sparkplug_core::numerics::round_bf16;
        let a = Eagle3Arch::tiny();
        let mut rng = sparkplug_format::fixture::Rng::new(5);
        let (mut exact, mut coarse) = (0, 0);
        for exponents in [[-149, 1], [-149, -100], [-133, -120], [-8, 8], [60, 120]] {
            let mut values = fixture::drafter(&a, DrafterKind::ThreeTap, rng.next_u64());
            for v in values.values_mut() {
                for group in v.chunks_mut(32) {
                    let [least, most] = exponents;
                    let e = least + (rng.next_u64() % (most - least + 1) as u64) as i32;
                    group.iter_mut().for_each(|x| *x = round_bf16((f64::from(*x) * 2f64.powi(e)) as f32));
                }
            }
            rescale(&mut values);
            for f in formats() {
                let plan = plan_with(&a, f);
                for (t, c) in plan.iter().zip(convert_with(&a, f, &values).unwrap()).filter(|(t, _)| t.store != Store::Taps) {
                    let source: Vec<f32> = t.sources.iter().flat_map(|name| values[name].clone()).collect();
                    let off = read_back(&c).iter().zip(&source).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
                    assert_eq!(c.max_abs_err, off, "{} in {f:?}, {exponents:?}", t.name);
                    assert_eq!(c.desc.flags & LOSSLESS_FROM_SOURCE != 0, off == 0.0, "{} in {f:?}, {exponents:?}", t.name);
                    assert_eq!(c.desc.crc32c, sparkplug_format::checksum::crc32c(&c.bytes));
                    *if off == 0.0 { &mut exact } else { &mut coarse } += 1;
                }
            }
        }
        assert!(exact > 50 && coarse > 50, "{exact} as they were, {coarse} not");
    }

    /// The largest values of a format are smaller than those of its source, and what rounds up to more is an
    /// infinity, or NaN once a zero point is taken from it.
    #[test]
    fn a_weight_that_is_too_large_for_its_format_is_refused() {
        let a = Eagle3Arch::tiny();
        let values = fixture::drafter(&a, DrafterKind::ThreeTap, 1);
        let largest_bf16 = f32::from_bits(0x7F7F_0000);
        for f in formats() {
            for t in plan_with(&a, f).iter().filter(|t| t.store != Store::Taps) {
                let large = if t.store == Store::RawBf16 { [f32::MAX, f32::MAX] } else { [largest_bf16, -largest_bf16] };
                let mut bad = values.clone();
                bad.get_mut(&t.sources[0]).unwrap()[..2].copy_from_slice(&large);
                rescale(&mut bad);
                let why = convert_with(&a, f, &bad).map(|_| ()).expect_err(t.name);
                assert!(matches!(&why, DrafterError::Format(m) if m.contains(t.name)), "{} in {f:?}: {why}", t.name);
            }
        }
    }

    /// The exporter's scale of a group of zeros is 0 ([`reference_qscale`]), which MXFP8 has no exponent for.
    #[test]
    fn a_group_of_zeros_needs_no_scale() {
        let a = Eagle3Arch::tiny();
        let mut values = fixture::drafter(&a, DrafterKind::ThreeTap, 1);
        let scales: Vec<String> = values.keys().filter(|name| name.ends_with(".qscale_weight")).cloned().collect();
        assert_eq!(scales.len(), 7);
        for name in &scales {
            // The second group holds the largest weight that the exporter still takes for nothing.
            let w = values.get_mut(&name.replace(".qscale_weight", ".weight")).unwrap();
            w[..32].fill(0.0);
            w[32..64].fill(0.0);
            w[40] = -f32::from_bits(1 << 16);
        }
        rescale(&mut values);
        for f in formats() {
            for (t, c) in plan_with(&a, f).iter().zip(convert_with(&a, f, &values).unwrap()).filter(|(t, _)| !t.scales.is_empty()) {
                assert!(values[&t.scales[0]].starts_with(&[0.0; 2]), "{}", t.name);
                assert_eq!(read_back(&c)[..64], values[&t.sources[0]][..64], "{} in {f:?}", t.name);
            }
        }
        // Weights that are something have a scale.
        for name in scales.iter().filter(|name| name.contains("attention")) {
            let mut bad = values.clone();
            bad.get_mut(name).unwrap()[2] = 0.0;
            let why = convert(&a, Precision::Production, &bad).map(|_| ()).expect_err(name);
            assert!(why.to_string().contains("not a power of two"), "{name}: {why}");
        }
    }
}

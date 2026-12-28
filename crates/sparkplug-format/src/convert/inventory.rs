//! Inventory (§8.2 step 1): what tensors an artifact holds for a NemoChonk-format checkpoint,
//! where each comes from and how it is transformed. Dimensions come from `params.json`, so the
//! same code converts the 95B reference checkpoint and the tiny fixture. A dense GQA checkpoint
//! (`Dims::dense`) has its own list ([`super::dense`]), and so has a Qwen4 MoE one (`Dims::qwen4`,
//! [`super::qwen4`]).
use sparkplug_core::layouts::{int4_stride, mxfp8_stride, packed_int4, ExpertGeom, FP8_BLOCK, W25_SIGN_MASK};
use sparkplug_core::weights::{TensorFormat, TensorRole, LAYER_GLOBAL};
use sparkplug_core::{ArchId, RecipeId};

use super::dense::{self, DenseDims, RopeRows, SourceLayout};
use super::rope::check_head;
use super::safetensors::Checkpoint;
use super::{dflash, muse, muse_packed, qwen4};
use crate::formats::{first_non_finite, fp8, nvfp4};
use crate::tables::SectionKind;
use crate::FormatError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    /// Dense MLP stored under its own sublayer index.
    Dense(u32),
    /// Latent MoE stored under the mixer's sublayer index; `ordinal` counts MoEs in block order.
    Moe {
        ordinal: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub index: u16,
    /// The mixer's checkpoint sublayer index.
    pub sub: u32,
    pub mixer: Mixer,
    pub ffn: Ffn,
}

/// Architecture hyper-parameters read from `params.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Dims {
    pub arch: ArchId,
    pub d: u64,
    pub vocab: u64,
    pub blocks: Vec<Block>,
    pub hidden: u64,
    pub gdp_heads: u64,
    pub gdp_dk: u64,
    pub gdp_dv: u64,
    pub gdp_householder: u64,
    pub dsa_q: u64,
    pub dsa_kv: u64,
    pub idx_heads: u64,
    pub idx_dim: u64,
    pub experts: u64,
    pub expert_hidden: u64,
    pub expert_latent: u64,
    pub has_mtp: bool,
    /// A dense GQA model: no blocks of the hybrid pattern, and every hybrid field 0.
    pub dense: Option<DenseDims>,
    /// A Qwen4 MoE model: no blocks of the hybrid pattern either, and of the hybrid's fields the
    /// experts alone.
    pub qwen4: Option<qwen4::Config>,
}

/// The most blocks of a model. The tensor table has 16 bits for the number of a block; the highest one means none
/// ([`LAYER_GLOBAL`]), and the one after the last block is the draft layer's.
pub(super) const MOST_BLOCKS: usize = LAYER_GLOBAL as usize - 1;

/// Parses the hybrid layer pattern: `M` GDP mixer, `*` DSA mixer, `-` dense MLP, `E` latent MoE.
pub fn parse_pattern(p: &str) -> Result<Vec<Block>, FormatError> {
    let mut blocks: Vec<Block> = Vec::new();
    let mut moe = 0;
    let mut open = false;
    for (i, c) in p.chars().enumerate() {
        match c {
            'M' | '*' if blocks.len() == MOST_BLOCKS => {
                return Err(FormatError::Inventory(format!("a layer pattern of more than {MOST_BLOCKS} blocks: the tensor table numbers no more")));
            }
            'M' | '*' => {
                blocks.push(Block { index: blocks.len() as u16, sub: i as u32, mixer: if c == 'M' { Mixer::Gdp } else { Mixer::Dsa }, ffn: Ffn::None });
                open = true;
            }
            '-' | 'E' => {
                let b = blocks.last_mut().filter(|_| open).ok_or_else(|| FormatError::Inventory(format!("pattern {p:?}: FFN at {i} without a mixer")))?;
                b.ffn = if c == '-' {
                    Ffn::Dense(i as u32)
                } else {
                    moe += 1;
                    Ffn::Moe { ordinal: moe - 1 }
                };
                open = false;
            }
            _ => return Err(FormatError::Inventory(format!("pattern {p:?}: unknown character {c:?}"))),
        }
    }
    Ok(blocks)
}

/// The product of `sizes`. They come from a file, so that they may be any numbers; `what` says which they are.
pub(super) fn product(what: &str, sizes: &[u64]) -> Result<u64, FormatError> {
    sizes.iter().try_fold(1u64, |n, &size| n.checked_mul(size)).ok_or_else(|| overflow(what, sizes, " × "))
}

/// Their sum.
fn sum(what: &str, sizes: &[u64]) -> Result<u64, FormatError> {
    sizes.iter().try_fold(0u64, |n, &size| n.checked_add(size)).ok_or_else(|| overflow(what, sizes, " + "))
}

fn overflow(what: &str, sizes: &[u64], sign: &str) -> FormatError {
    let sizes: Vec<String> = sizes.iter().map(u64::to_string).collect();
    FormatError::Inventory(format!("{what}: {} overflows", sizes.join(sign)))
}

/// The rows of a projection for `heads` heads, a number that `params.json` calls `key`.
fn head_rows(key: &str, heads: u64, head_dim: u64) -> Result<u64, FormatError> {
    product(&format!("params.json: {key} × head_dim"), &[heads, head_dim])
}

/// Whether the tensor table has room for a tensor with these sides: 32 bits for each.
fn fits(shape: &[u64]) -> bool {
    shape.iter().all(|&n| n <= u32::MAX as u64)
}

pub(super) fn check_shape(name: &str, shape: &[u64]) -> Result<(), FormatError> {
    if !fits(shape) {
        return Err(FormatError::Inventory(format!("{name}: a side of {shape:?} is more than the tensor table holds")));
    }
    Ok(())
}

impl Dims {
    pub fn from_params(json: &[u8]) -> Result<Dims, FormatError> {
        let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| FormatError::Inventory(format!("params.json: {e}")))?;
        if dense::is_dense(&v) {
            let (arch, d, vocab, hidden, dd) = dense::parse(&v)?;
            let (dsa_q, dsa_kv) = (head_rows("n_heads", dd.q_heads, dd.head_dim)?, head_rows("n_kv_heads", dd.kv_heads, dd.head_dim)?);
            check_head("params.json", dd.head_dim)?;
            let has_mtp = dd.drafter.is_some();
            return Ok(Dims { hidden, dsa_q, dsa_kv, has_mtp, dense: Some(dd), ..Dims::without_blocks(arch, d, vocab) });
        }
        if qwen4::is_canonical(&v) {
            let c = qwen4::Config::from_canonical(&v)?;
            return Ok(Dims {
                experts: c.moe.experts,
                expert_hidden: c.moe.hidden,
                expert_latent: c.dim,
                has_mtp: c.draft,
                ..Dims { qwen4: Some(c.clone()), ..Dims::without_blocks(c.arch, c.dim, c.vocab) }
            });
        }
        let get = |path: &str| -> Result<u64, FormatError> {
            let mut x = &v;
            for k in path.split('.') {
                x = &x[k];
            }
            x.as_u64().ok_or_else(|| FormatError::Inventory(format!("params.json: missing integer {path}")))
        };
        let pattern = v["hybrid_layer_pattern"].as_str().ok_or_else(|| FormatError::Inventory("params.json: no hybrid_layer_pattern".into()))?;
        if pattern.chars().count() as u64 != get("n_layers")? {
            return Err(FormatError::Inventory("params.json: n_layers differs from the pattern length".into()));
        }
        let arch = match v["sparkplug_arch"].as_str() {
            Some("tiny_fixture") => ArchId::TINY_FIXTURE,
            None | Some("nemochonk_nano") => ArchId::NEMOCHONK_NANO,
            Some(o) => return Err(FormatError::Unsupported(format!("architecture {o}"))),
        };
        let d = Dims {
            arch,
            d: get("dim")?,
            vocab: get("vocab_size")?,
            blocks: parse_pattern(pattern)?,
            hidden: get("hidden_dim")?,
            gdp_heads: get("gdp.n_qk_heads")?,
            gdp_dk: get("gdp.qk_head_dim")?,
            gdp_dv: get("gdp.v_head_dim")?,
            gdp_householder: get("gdp.num_householder")?,
            dsa_q: head_rows("n_heads", get("n_heads")?, get("head_dim")?)?,
            dsa_kv: head_rows("n_kv_heads", get("n_kv_heads")?, get("head_dim")?)?,
            idx_heads: get("dsa.n_heads")?,
            idx_dim: get("dsa.head_dim")?,
            experts: get("moe.num_experts")?,
            expert_hidden: get("moe.expert_hidden_dim")?,
            expert_latent: get("moe.expert_latent_dim")?,
            // A number that is left out means that there is none. Any other value is no number of layers.
            has_mtp: !v["mtp"]["n_layers"].is_null() && get("mtp.n_layers")? > 0,
            dense: None,
            qwen4: None,
        };
        Ok(d)
    }

    /// A model of another family than the hybrid, before what it has instead.
    fn without_blocks(arch: ArchId, d: u64, vocab: u64) -> Dims {
        Dims {
            arch,
            d,
            vocab,
            blocks: vec![],
            hidden: 0,
            gdp_heads: 0,
            gdp_dk: 0,
            gdp_dv: 0,
            gdp_householder: 0,
            dsa_q: 0,
            dsa_kv: 0,
            idx_heads: 0,
            idx_dim: 0,
            experts: 0,
            expert_hidden: 0,
            expert_latent: 0,
            has_mtp: false,
            dense: None,
            qwen4: None,
        }
    }

    /// Whether the blocks are those of the hybrid's layer pattern.
    pub fn is_hybrid(&self) -> bool {
        self.dense.is_none() && self.qwen4.is_none()
    }

    /// Shape and values of `ROPE_INV_FREQ`, in a model that has the table: they follow from the
    /// parameters.
    pub fn rope_table(&self) -> Option<(Vec<u64>, Vec<f32>)> {
        self.dense.as_ref().map(DenseDims::rope_table).or_else(|| self.qwen4.as_ref().map(qwen4::Config::rope_table))
    }

    /// Rows of the GDP mixer's projections: q, k, v and the output's gate.
    pub fn gdp_dims(&self) -> Result<(u64, u64, u64, u64), FormatError> {
        let (h, nh) = (self.gdp_heads, self.gdp_householder);
        let rows = |of: &[u64]| product("params.json: the rows of gdp's heads", of);
        Ok((rows(&[h, self.gdp_dk])?, rows(&[h, nh, self.gdp_dk])?, rows(&[h, nh, self.gdp_dv])?, rows(&[h, self.gdp_dv])?))
    }

    pub fn expert_geom(&self) -> ExpertGeom {
        ExpertGeom { n_mid: self.expert_hidden as usize, k_lat: self.expert_latent as usize }
    }

    /// Checkpoint sublayer indices of the latent MoEs, in block order (the W25 directory).
    pub fn moe_sublayers(&self) -> Vec<u32> {
        self.blocks.iter().filter(|b| matches!(b.ffn, Ffn::Moe { .. })).map(|b| b.sub).collect()
    }

    /// The layer value of the MTP block, which is the one after the last block.
    pub fn mtp_layer(&self) -> u16 {
        self.qwen4.as_ref().map_or(self.blocks.len(), |c| c.mixers.len()) as u16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecKey {
    Trunk,
    Head,
    Mtp,
    Embed,
    /// The routed experts of this block's MoE.
    Experts(u16),
    /// The n-gram table, which no tier makes resident: behind the others, so that what is resident is one range.
    Ngram,
    /// The image encoder ([`super::vision`]): behind everything that a server without pictures reads.
    Vision,
}

impl SecKey {
    /// The section's kind and index in the section table (§3.2).
    pub fn kind_and_index(self) -> (SectionKind, u32) {
        match self {
            SecKey::Trunk => (SectionKind::Trunk, 0),
            SecKey::Head => (SectionKind::Head, 0),
            SecKey::Mtp => (SectionKind::Mtp, 0),
            SecKey::Embed => (SectionKind::Embed, 0),
            SecKey::Experts(b) => (SectionKind::Experts, b as u32),
            SecKey::Ngram => (SectionKind::Ngram, 0),
            SecKey::Vision => (SectionKind::Vision, 0),
        }
    }
}

/// Where a tensor's bytes come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Src {
    /// Concatenation of checkpoint tensors, verbatim.
    Raw(Vec<String>),
    /// Row-stacked BF16 matrices, quantized to INT4-g32.
    Int4(Vec<String>),
    /// As `Int4`, with the rows of the q and k heads as the artifact's rotation needs them:
    /// permuted from interleaved pairs to rotate-half, multiplied by YaRN's attention factor.
    Int4Rope {
        parts: Vec<String>,
        rope: RopeRows,
    },
    /// The RoPE inverse frequencies, derived from the parameters ([`Dims::rope_table`]).
    RopeInvFreq,
    /// Norm weights the checkpoint stores around zero, as the factors `1 + w` ([`muse::centered`]). Those of
    /// a release that is taken as it is are [`Src::Raw`].
    Centered(Vec<String>),
    /// The rows of a BF16 matrix over their RMS ([`muse::normed_rows`]).
    NormedRows {
        part: String,
        eps: f64,
    },
    /// Row-stacked modules of an INT4 release, in its codes ([`muse_packed`]). Names without `.weight`.
    Packed(Vec<String>),
    /// The rows of one such module, for a table: each with the reciprocal of its RMS.
    PackedRows {
        part: String,
        eps: f64,
    },
    /// Concatenation of BF16 tensors, as FP32.
    Widened(Vec<String>),
    /// Rows of the LM head selected by the shortlist (`MTP_DRAFT_HEAD`).
    DraftHead,
    /// Row-stacked BF16 matrices with their `qscale_weight`, converted to MXFP8. Names without `.weight`.
    Mxfp8Scaled(Vec<String>),
    /// A BF16 matrix converted to MXFP8 with online scales.
    Mxfp8Online(String),
    /// W25 directory entry `n`.
    W25(usize),
    /// `<prefix>.experts.{e}.{w1,w2}.{weight,weight_scale}`.
    Mxfp4(String),
    /// The routed experts `<prefix>` of a Qwen4 MoE release, in the form it has them in, verbatim
    /// ([`qwen4::expert_record`]).
    Experts(qwen4::Form, String),
    /// Parameters of a Qwen4 MoE model, in the order the artifact has them in: BF16, FP32, or
    /// quantized to INT4-g32.
    Qwen4(qwen4::Stored),
    Q2Codes,
    Q2Params,
    Shortlist,
}

impl Src {
    /// The checkpoint tensors a dense artifact's tensor is made from.
    pub fn dense_sources(&self) -> Vec<String> {
        match self {
            Src::Raw(p) | Src::Int4(p) | Src::Int4Rope { parts: p, .. } | Src::Centered(p) | Src::Widened(p) => p.clone(),
            Src::NormedRows { part, .. } => vec![part.clone()],
            _ => self.modules().iter().flat_map(|m| muse_packed::tensors_of(m)).collect(),
        }
    }

    /// The modules of an INT4 release whose codes the tensor holds.
    pub fn modules(&self) -> &[String] {
        match self {
            Src::Packed(parts) => parts,
            Src::PackedRows { part, .. } => std::slice::from_ref(part),
            _ => &[],
        }
    }
}

/// One tensor of the plan; `offset` is filled by the layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Planned {
    pub name: String,
    pub role: TensorRole,
    pub layer: u16,
    pub format: TensorFormat,
    pub shape: Vec<u32>,
    pub section: SecKey,
    pub bytes: u64,
    pub stride: u64,
    pub sub_offsets: [u64; 4],
    pub group: u32,
    pub tile_rows: u32,
    pub aux: u64,
    pub src: Src,
    pub offset: u64,
}

pub(super) struct Builder<'a> {
    pub out: Vec<Planned>,
    pub ckpt: Option<&'a Checkpoint>,
}

fn names(prefix: &str, parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| format!("{prefix}{p}")).collect()
}

impl Builder<'_> {
    pub fn push(&mut self, p: Planned) {
        self.out.push(p);
    }

    /// A side that the tensor table has no room for makes a tensor of `u64::MAX` bytes, and [`tensors`]
    /// refuses a list with one: not every caller has an error to return.
    #[allow(clippy::too_many_arguments)]
    pub fn base(name: String, role: TensorRole, layer: u16, format: TensorFormat, shape: &[u64], section: SecKey, bytes: u64, src: Src) -> Planned {
        Planned {
            name,
            role,
            layer,
            format,
            shape: shape.iter().map(|&x| x as u32).collect(),
            section,
            bytes: if fits(shape) { bytes } else { u64::MAX },
            stride: 0,
            sub_offsets: [0; 4],
            group: 0,
            tile_rows: 0,
            aux: 0,
            src,
            offset: 0,
        }
    }

    /// Checks that `parts` of `dtype` are what a tensor of `shape` is when they are put one behind the other: vectors, or
    /// rows as long as its own. A matrix that lies on its side has as many elements, and is another one.
    fn check_concat(&self, parts: &[String], dtype: &str, shape: &[u64], what: &str) -> Result<(), FormatError> {
        let elems = product(what, shape)?;
        let Some(c) = self.ckpt else { return Ok(()) };
        let mut total = 0u64;
        for p in parts {
            let e = c.entry(p)?;
            // A side of 1 changes nothing about the order: a kernel is [n, 1, 4] here and [n, 4] there.
            let sides: Vec<u64> = e.shape.iter().copied().filter(|n| *n != 1).collect();
            if e.dtype != dtype || (sides.len() > 1 && sides.last() != shape.last()) {
                let row = shape.last().unwrap_or(&1);
                return Err(FormatError::Inventory(format!("{p}: expected {dtype}, a vector or rows of {row}, checkpoint has {} {:?}", e.dtype, e.shape)));
            }
            total = total.saturating_add(e.elems());
        }
        if total != elems {
            return Err(FormatError::Inventory(format!("{what}: sources hold {total} elements, expected {elems}")));
        }
        Ok(())
    }

    /// Checks row-stacked matrices `[n_i, k]` with Σ n_i = n.
    fn check_rows(&self, parts: &[String], n: u64, k: u64, what: &str) -> Result<(), FormatError> {
        let Some(c) = self.ckpt else { return Ok(()) };
        let mut rows = 0u64;
        for p in parts {
            let e = c.entry(p)?;
            if e.dtype != "BF16" || e.shape.len() != 2 || e.shape[1] != k {
                return Err(FormatError::Inventory(format!("{p}: expected BF16 [_, {k}], checkpoint has {} {:?}", e.dtype, e.shape)));
            }
            rows = rows.saturating_add(e.shape[0]);
        }
        if rows != n {
            return Err(FormatError::Inventory(format!("{what}: sources stack to {rows} rows, expected {n}")));
        }
        Ok(())
    }

    pub fn raw(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, shape: &[u64], parts: Vec<String>) -> Result<(), FormatError> {
        self.derived(name, role, layer, sec, shape, Src::Raw(parts))
    }

    /// BF16 values from BF16 sources that hold as many elements: theirs, or computed from them.
    fn derived(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, shape: &[u64], src: Src) -> Result<(), FormatError> {
        check_shape(&name, shape)?;
        self.check_concat(&src.dense_sources(), "BF16", shape, &name)?;
        self.bf16(name, role, layer, sec, shape, src);
        Ok(())
    }

    pub fn bf16(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, shape: &[u64], src: Src) {
        self.floats(name, role, layer, sec, TensorFormat::RawBf16, shape, src);
    }

    /// Values in `RAW_BF16` or `RAW_F32`. A size that 64 bits do not hold stays the largest they do, which
    /// [`tensors`] refuses.
    #[allow(clippy::too_many_arguments)]
    pub fn floats(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, format: TensorFormat, shape: &[u64], src: Src) {
        let width = if format == TensorFormat::RawF32 { 4u64 } else { 2 };
        let bytes = shape.iter().fold(width, |n, &side| n.saturating_mul(side));
        let mut p = Self::base(name, role, layer, format, shape, sec, bytes, src);
        p.stride = shape.last().copied().unwrap_or(1).saturating_mul(width);
        self.push(p);
    }

    /// The frequencies of the model's rotation ([`Dims::rope_table`]).
    /// The frequencies of a rotation. Its numbers may be ones for which the formula gives infinities, or no numbers.
    pub fn rope_table(&mut self, (shape, table): (Vec<u64>, Vec<f32>)) -> Result<(), FormatError> {
        if let Some(i) = first_non_finite(&table) {
            return Err(FormatError::Inventory(format!(
                "rope.inv_freq: frequency {i} would be {}: the rotation has numbers that its formula is not for",
                table[i]
            )));
        }
        let bytes = table.len() as u64 * 4;
        let (role, sec) = (TensorRole::RopeInvFreq, SecKey::Trunk);
        let mut f = Self::base("rope.inv_freq".into(), role, LAYER_GLOBAL, TensorFormat::RawF32, &shape, sec, bytes, Src::RopeInvFreq);
        f.stride = shape[shape.len() - 1] * 4;
        self.push(f);
        Ok(())
    }

    fn raw_f32(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, n: u64, part: String) -> Result<(), FormatError> {
        check_shape(&name, &[n])?;
        self.check_concat(std::slice::from_ref(&part), "F32", &[n], &name)?;
        let mut p = Self::base(name, role, layer, TensorFormat::RawF32, &[n], sec, n * 4, Src::Raw(vec![part]));
        p.stride = n * 4;
        self.push(p);
        Ok(())
    }

    fn check_tile(name: &str, n: u64, k: u64) -> Result<(), FormatError> {
        check_shape(name, &[n, k])?;
        if n % 16 != 0 || k % 32 != 0 {
            return Err(FormatError::Inventory(format!("{name}: [{n}, {k}] is not a multiple of [16, 32]")));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn int4(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, n: u64, k: u64, src: Src) -> Result<(), FormatError> {
        Self::check_tile(&name, n, k)?;
        if let Src::Int4(parts) | Src::Int4Rope { parts, .. } = &src {
            self.check_rows(parts, n, k, &name)?;
        }
        let stride = int4_stride(k);
        let bytes = product(&name, &[n / 16, stride])?;
        let mut p = Self::base(name, role, layer, TensorFormat::Int4G32T16, &[n, k], sec, bytes, src);
        p.stride = stride;
        p.sub_offsets = crate::formats::int4::sub_offsets(k);
        p.group = 32;
        p.tile_rows = 16;
        self.push(p);
        Ok(())
    }

    /// The 4-bit codes of a release: the modules `parts` of `k` columns, stacked, each with its rows.
    pub fn packed(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, k: u64, parts: Vec<(String, u64)>) -> Result<(), FormatError> {
        let n = sum(&name, &parts.iter().map(|(_, n)| *n).collect::<Vec<_>>())?;
        if n % 16 != 0 {
            return Err(FormatError::Inventory(format!("{name}: {n} rows are no whole number of tiles of 16")));
        }
        check_shape(&name, &[n, k])?;
        self.expect_packed(&name, k, &parts)?;
        let (stride, so) = (packed_int4::tile_stride(k), packed_int4::tile_sub_offsets(k));
        let bytes = product(&name, &[n / 16, stride])?;
        let src = Src::Packed(parts.into_iter().map(|(module, _)| module).collect());
        self.push_packed(Self::base(name, role, layer, TensorFormat::PackedInt4G256, &[n, k], sec, bytes, src), stride, so, 16);
        Ok(())
    }

    /// The same for a table `[n, k]` that is looked up by the row.
    fn packed_rows(&mut self, name: String, role: TensorRole, sec: SecKey, [n, k]: [u64; 2], part: String, eps: f64) -> Result<(), FormatError> {
        check_shape(&name, &[n, k])?;
        self.expect_packed(&name, k, &[(part.clone(), n)])?;
        let (stride, so) = (packed_int4::row_stride(k), packed_int4::row_sub_offsets(k));
        let bytes = product(&name, &[n, stride])?;
        let src = Src::PackedRows { part, eps };
        self.push_packed(Self::base(name, role, LAYER_GLOBAL, TensorFormat::PackedInt4G256, &[n, k], sec, bytes, src), stride, so, 1);
        Ok(())
    }

    fn expect_packed(&self, name: &str, k: u64, parts: &[(String, u64)]) -> Result<(), FormatError> {
        if k == 0 || k % packed_int4::RUN as u64 != 0 {
            return Err(FormatError::Inventory(format!("{name}: {k} columns are no whole number of runs of {}", packed_int4::RUN)));
        }
        let Some(c) = self.ckpt else { return Ok(()) };
        parts.iter().try_for_each(|(module, n)| muse_packed::expect(c, module, *n, k))
    }

    fn push_packed(&mut self, mut p: Planned, stride: u64, sub_offsets: [u64; 4], tile_rows: u32) {
        (p.stride, p.sub_offsets, p.tile_rows, p.group) = (stride, sub_offsets, tile_rows, packed_int4::RUN as u32);
        self.push(p);
    }

    /// BF16 values from as many of the source's, in FP32.
    pub fn widened(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, shape: &[u64], src: Src) -> Result<(), FormatError> {
        check_shape(&name, shape)?;
        self.check_concat(&src.dense_sources(), "BF16", shape, &name)?;
        self.floats(name, role, layer, sec, TensorFormat::RawF32, shape, src);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mxfp8(&mut self, name: String, role: TensorRole, layer: u16, sec: SecKey, n: u64, k: u64, src: Src) -> Result<(), FormatError> {
        Self::check_tile(&name, n, k)?;
        match &src {
            Src::Mxfp8Scaled(bases) => {
                let w: Vec<String> = bases.iter().map(|b| format!("{b}.weight")).collect();
                self.check_rows(&w, n, k, &name)?;
                if let Some(c) = self.ckpt {
                    for b in bases {
                        let ws = c.entry(&format!("{b}.weight"))?.shape[0];
                        c.expect(&format!("{b}.qscale_weight"), &[ws, k / 32], "F32")?;
                    }
                }
            }
            Src::Mxfp8Online(w) => self.check_rows(std::slice::from_ref(w), n, k, &name)?,
            _ => unreachable!(),
        }
        let stride = mxfp8_stride(k);
        let bytes = product(&name, &[n / 16, stride])?;
        let mut p = Self::base(name, role, layer, TensorFormat::Mxfp8T16, &[n, k], sec, bytes, src);
        p.stride = stride;
        p.sub_offsets = crate::formats::mxfp8::sub_offsets(k);
        p.group = 32;
        p.tile_rows = 16;
        self.push(p);
        Ok(())
    }

    pub fn experts(&mut self, name: String, layer: u16, sec: SecKey, dims: &Dims, format: TensorFormat, src: Src) -> Result<(), FormatError> {
        let shape = [dims.experts, dims.expert_hidden, dims.expert_latent];
        check_shape(&name, &shape)?;
        // A record has fewer than eight bytes for each element of `W1`, in every format. Where 64 bits hold
        // those, they hold all that the geometry adds up.
        product(&name, &[8, dims.expert_hidden, dims.expert_latent])?;
        let g = dims.expert_geom();
        let (so, stride, group, aux) = match format {
            TensorFormat::W25Q2 => {
                // A scale covers 64 columns of a row, and a record has room for whole groups alone: the columns
                // after the last one would have no scale, and a kernel would read them with another row's.
                if dims.expert_hidden % 64 != 0 || dims.expert_latent % 64 != 0 {
                    return Err(FormatError::Inventory(format!(
                        "{name}: W25 experts of {} × {}, and a scale covers 64 columns",
                        dims.expert_hidden, dims.expert_latent
                    )));
                }
                let (so, s) = g.w25_sub_offsets();
                (so, s, 64, W25_SIGN_MASK)
            }
            TensorFormat::Fp8B128 => (g.fp8_sub_offsets().0, fp8::stride(g), FP8_BLOCK as u32, 0),
            TensorFormat::Nvfp4 => (g.nvfp4_sub_offsets().0, nvfp4::stride(g), ExpertGeom::NVFP4_GROUP as u32, 0),
            _ => {
                let (so, s) = g.mxfp4_sub_offsets();
                (so, s, 32, 0)
            }
        };
        if let (Src::Mxfp4(prefix), Some(c)) = (&src, self.ckpt) {
            let (hid, lat) = (dims.expert_hidden, dims.expert_latent);
            for e in 0..dims.experts {
                let x = format!("{prefix}.experts.{e}");
                c.expect(&format!("{x}.w1.weight"), &[hid, lat / 2], "U8")?;
                c.expect(&format!("{x}.w1.weight_scale"), &[hid, lat / 32], "U8")?;
                c.expect(&format!("{x}.w2.weight"), &[lat, hid / 2], "U8")?;
                c.expect(&format!("{x}.w2.weight_scale"), &[lat, hid / 32], "U8")?;
            }
        }
        let bytes = product(&name, &[dims.experts, stride])?;
        let mut p = Self::base(name, TensorRole::MoeExperts, layer, format, &shape, sec, bytes, src);
        p.stride = stride;
        p.sub_offsets = so;
        p.group = group;
        p.aux = aux;
        self.push(p);
        Ok(())
    }

    fn logits(prefix: &str) -> Vec<String> {
        names(prefix, &["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"])
    }
}

/// The Q2 screen of a `[v, d]` LM head (HEAD section).
pub(super) fn q2_screen(b: &mut Builder, v: u64, d: u64) -> Result<(), FormatError> {
    use TensorRole as R;
    let h = SecKey::Head;
    check_shape("head.q2", &[v, d])?;
    if v % 16 != 0 || d % 64 != 0 {
        return Err(FormatError::Inventory(format!("Q2 screen needs V % 16 == 0 and D % 64 == 0 (V {v}, D {d})")));
    }
    let (tiles, groups) = (v / 16, d / 64);
    let mut c = Builder::base(
        "head.q2.codes".into(),
        R::HeadQ2Codes,
        LAYER_GLOBAL,
        TensorFormat::Q2G64Codes,
        &[tiles, groups, 64],
        h,
        tiles * groups * 256,
        Src::Q2Codes,
    );
    c.stride = groups * 256;
    c.group = 64;
    b.push(c);
    let mut p = Builder::base(
        "head.q2.params".into(),
        R::HeadQ2Params,
        LAYER_GLOBAL,
        TensorFormat::Q2G64Params,
        &[tiles, groups, 16, 2],
        h,
        tiles * groups * 64,
        Src::Q2Params,
    );
    p.stride = groups * 64;
    p.group = 64;
    b.push(p);
    Ok(())
}

/// The tensor list of a dense GQA checkpoint (recipe `int4`): per block the RMSNorm weights, the
/// fused QKV projection (q heads, k heads, v heads; rotate-half rows), the output projection and
/// the SwiGLU MLP's gate (`w1`), up (`w3`) and down (`w2`) projections; the final norm and the RoPE
/// inverse frequencies; the head and its Q2 screen; the embeddings. In Muse-Glimmer's block a norm
/// tensor has two rows, before and after its sublayer, and the QKV projection ends with the gate's.
///
/// With the recipe `packed-int4` the matrices and the embeddings are the codes of Muse-Glimmer's INT4
/// release and the norms its own weights, the head has no screen, and the drafter's tensors ([`dflash`]) come
/// after it, if there is one.
fn dense_tensors(dims: &Dims, dd: &DenseDims, recipe: RecipeId, shortlist_rows: Option<u64>, ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    use TensorRole as R;
    let packed = recipe == RecipeId::PACKED_INT4;
    if recipe != RecipeId::INT4 && !packed {
        return Err(FormatError::Unsupported(format!("recipe {} on a dense checkpoint, which has no routed experts (its recipe is int4)", recipe.name())));
    }
    if packed && dd.block.is_none() {
        return Err(FormatError::Unsupported("recipe packed-int4 keeps the codes of Muse-Glimmer's INT4 release, and this is another model".into()));
    }
    if !packed && dd.drafter.is_some() {
        return Err(FormatError::Unsupported("the drafter goes with Muse-Glimmer's INT4 release (recipe packed-int4)".into()));
    }
    if shortlist_rows.is_some() {
        return Err(FormatError::Inventory("a dense artifact has no draft head: a shortlist does not apply".into()));
    }
    let mut b = Builder { out: Vec::new(), ckpt };
    let (d, v, muse) = (dims.d, dims.vocab, dd.block.is_some());
    let (q, kv) = (head_rows("n_heads", dd.q_heads, dd.head_dim)?, head_rows("n_kv_heads", dd.kv_heads, dd.head_dim)?);
    // `qkv_rows` and `rope_rows` add up some of these or all of them.
    sum("params.json: the rows of the heads", &[q, kv, kv, q])?;
    let (qkv_rows, rope) = (dd.qkv_rows().0, dd.rope_rows());
    let t = SecKey::Trunk;
    let norm = |b: &mut Builder, name: String, role, layer, parts: Vec<String>| match muse {
        true if packed => b.raw(name, role, layer, t, &[2, d], parts),
        true => b.derived(name, role, layer, t, &[2, d], Src::Centered(parts)),
        false => b.raw(name, role, layer, t, &[d], parts),
    };
    for l in 0..dd.layers {
        let (bi, s) = (l as u16, dd.layout.block(l));
        let n = |r: &str| format!("blk.{bi}.{r}");
        norm(&mut b, n("attn_norm"), R::ResidMixerNorm, bi, s.attn_norm)?;
        let matrix = |b: &mut Builder, name: String, role, rows: u64, k: u64, part: String| match packed {
            true => b.packed(name, role, bi, t, k, vec![(module(&part), rows)]),
            false => b.int4(name, role, bi, t, rows, k, Src::Int4(vec![part])),
        };
        if packed {
            let parts = s.qkv.iter().map(|p| module(p)).zip([q, kv, kv, q]).collect();
            b.packed(n("attn.qkv"), R::AttnQkv, bi, t, d, parts)?;
        } else {
            let qkv = if rope.is_identity() { Src::Int4(s.qkv) } else { Src::Int4Rope { parts: s.qkv, rope } };
            b.int4(n("attn.qkv"), R::AttnQkv, bi, t, qkv_rows, d, qkv)?;
        }
        matrix(&mut b, n("attn.o_proj"), R::AttnOproj, d, q, s.wo)?;
        norm(&mut b, n("ffn_norm"), R::ResidFfnNorm, bi, s.ffn_norm)?;
        matrix(&mut b, n("mlp.w1"), R::MlpW1, dims.hidden, d, s.w1)?;
        matrix(&mut b, n("mlp.w3"), R::MlpW3, dims.hidden, d, s.w3)?;
        matrix(&mut b, n("mlp.w2"), R::MlpW2, d, dims.hidden, s.w2)?;
    }
    let names = dd.layout.globals();
    b.raw("final.norm".into(), R::FinalNorm, LAYER_GLOBAL, t, &[d], vec![names.norm.into()])?;
    b.rope_table(dd.rope_table())?;

    if packed {
        b.packed("head.lm".into(), R::HeadInt4, LAYER_GLOBAL, SecKey::Head, d, vec![(module(names.head), v)])?;
        b.packed_rows("embed.tok".into(), R::EmbedTok, SecKey::Embed, [v, d], module(names.embed), dd.norm_eps)?;
        if let Some(drafter) = &dd.drafter {
            // Its sources are in a checkpoint of its own: `dflash::read` has looked at them.
            b.out.extend(dflash::tensors(dims, drafter, None)?);
        }
        return Ok(b.out);
    }
    let head = if dd.tied { names.embed } else { names.head };
    b.int4("head.lm".into(), R::HeadInt4, LAYER_GLOBAL, SecKey::Head, v, d, Src::Int4(vec![head.into()]))?;
    q2_screen(&mut b, v, d)?;
    let (embed, sec) = (String::from(names.embed), SecKey::Embed);
    if muse {
        b.derived("embed.tok".into(), R::EmbedTok, LAYER_GLOBAL, sec, &[v, d], Src::NormedRows { part: embed, eps: dd.norm_eps })?;
    } else {
        b.raw("embed.tok".into(), R::EmbedTok, LAYER_GLOBAL, sec, &[v, d], vec![embed])?;
    }
    Ok(b.out)
}

/// The module whose weight the checkpoint would call `weight`, if it were not quantized.
fn module(weight: &str) -> String {
    weight.strip_suffix(".weight").unwrap_or(weight).to_string()
}

/// The two tensors that grafting a 3-tap EAGLE-3 drafter on adds to the MTP block (ADR-013 §2.4); the
/// others it replaces in place. One fuses the three taps, in the `format` it has, which is one of three
/// a graft writes (INT4 if there is nothing to go by); the other lists the layers they are taken from.
pub fn drafter(dims: &Dims, format: Option<TensorFormat>) -> Result<Vec<Planned>, FormatError> {
    use TensorRole as R;
    let mut b = Builder { out: Vec::new(), ckpt: None };
    let (d, ml, sec) = (dims.d, dims.mtp_layer(), SecKey::Mtp);
    let (name, role, part) = (String::from("mtp.eagle3.fc_3tap"), R::MtpFc3Tap, String::from("mtp_fc_3tap.weight"));
    let columns = product(&name, &[3, d])?;
    match format.unwrap_or(TensorFormat::Int4G32T16) {
        TensorFormat::Int4G32T16 => b.int4(name, role, ml, sec, d, columns, Src::Int4(vec![part]))?,
        TensorFormat::Mxfp8T16 => b.mxfp8(name, role, ml, sec, d, columns, Src::Mxfp8Online(part))?,
        TensorFormat::RawBf16 => b.raw(name, role, ml, sec, &[d, columns], vec![part])?,
        f => return Err(FormatError::Invalid(format!("{name}: format {}, a graft writes INT4G32_T16, MXFP8_T16 or RAW_BF16", f.name()))),
    }
    let mut taps = Builder::base("mtp.eagle3.taps".into(), R::MtpTaps, ml, TensorFormat::RawU32, &[3], sec, 12, Src::Raw(vec![]));
    taps.stride = 12;
    b.push(taps);
    Ok(b.out)
}

/// A part of the source model an artifact does without, by design.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftOut {
    pub what: &'static str,
    /// Name prefixes of its tensors in the checkpoint.
    pub prefixes: Vec<&'static str>,
    pub tensors: u64,
    pub bytes: u64,
}

impl std::fmt::Display for LeftOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} tensors, {} bytes ({}*)", self.what, self.tensors, self.bytes, self.prefixes.join("*, "))
    }
}

/// Accounts for every tensor of a dense checkpoint ([`account`]).
pub fn left_out(dd: &DenseDims, planned: &[Planned], ckpt: &Checkpoint) -> Result<Option<LeftOut>, FormatError> {
    // A drafter's are in its own checkpoint.
    let read = planned.iter().filter(|p| p.section != SecKey::Mtp).flat_map(|p| p.src.dense_sources()).collect();
    let muse = matches!(dd.layout, SourceLayout::MuseGlimmer | SourceLayout::MusePacked);
    let vision: &[&'static str] = if muse { &muse::VISION } else { &[] };
    account(ckpt, &read, "the vision encoder and its projection, left out", vision)
}

/// Name prefixes of a hybrid checkpoint's vision encoder, the norm and the patch merger after it, and its adapter
/// into the text model.
pub const HYBRID_VISION: [&str; 4] = ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."];

/// Check hybrid names against the planned sources before staging. The builder already checks
/// required inputs and their shapes. Here we also account for anything else in the headers.
/// Keep these diagnostics out of the serialized plan and provenance.
pub(super) fn account_hybrid(dims: &Dims, params: &[u8], planned: &[Planned], ckpt: &Checkpoint) -> Result<Option<LeftOut>, FormatError> {
    use std::collections::HashMap;
    use TensorRole as R;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Source {
        Read,
        RequantizedScale,
        ReplacedByW25,
        DisabledDraft,
        OmittedEncoder,
    }
    use Source::*;

    fn duplicate(key: &str, a: Source, b: Source) -> FormatError {
        let issue = if a == b { "repeated" } else { "conflicting" };
        FormatError::Inventory(format!("{key}: {issue} hybrid source assignments ({a:?}, {b:?})"))
    }

    fn assign(map: &mut HashMap<String, Source>, key: String, how: Source) -> Result<(), FormatError> {
        use std::collections::hash_map::Entry;
        match map.entry(key) {
            Entry::Occupied(e) => Err(duplicate(e.key(), *e.get(), how)),
            Entry::Vacant(e) => {
                e.insert(how);
                Ok(())
            }
        }
    }

    let mut names = HashMap::new();
    let mut experts = HashMap::new();
    let layers = dims.moe_sublayers();
    // A checkpoint can still carry the draft block with mtp.n_layers set to zero.
    // Use the same planner to identify its sources, without admitting arbitrary mtp_* names.
    let mut disabled = Vec::new();
    if !dims.has_mtp && ckpt.tensors.keys().any(|n| n.starts_with("mtp_")) {
        let with_draft = Dims { has_mtp: true, ..dims.clone() };
        disabled = hybrid_tensors(&with_draft, RecipeId::MXFP4, None, None)?;
        disabled.retain(|t| t.section == SecKey::Mtp);
    }
    for (t, how) in planned.iter().map(|t| (t, Read)).chain(disabled.iter().map(|t| (t, DisabledDraft))) {
        match &t.src {
            Src::Mxfp8Online(n) => {
                assign(&mut names, n.clone(), how)?;
            }
            Src::Mxfp8Scaled(parts) => {
                for part in parts {
                    let weight = format!("{part}.weight");
                    if ckpt.tensors.contains_key(&weight) {
                        assign(&mut names, format!("{part}.qscale_weight"), how)?;
                    }
                    assign(&mut names, weight, how)?;
                }
            }
            Src::Mxfp4(prefix) => {
                assign(&mut experts, prefix.clone(), how)?;
            }
            Src::W25(i) => {
                assign(&mut experts, format!("layers.{}", layers[*i]), ReplacedByW25)?;
            }
            Src::Int4(parts) if how == Read && matches!(t.role, R::MlpW1 | R::MlpW2 | R::MoeSharedW1 | R::MoeSharedW2 | R::MtpEagle) => {
                for part in parts {
                    assign(&mut names, part.clone(), Read)?;
                    if ckpt.tensors.contains_key(part) {
                        assign(&mut names, format!("{}.qscale_weight", module(part)), RequantizedScale)?;
                    }
                }
            }
            _ => {
                for name in t.src.dense_sources() {
                    assign(&mut names, name, how)?;
                }
            }
        }
    }

    let vision = planned.iter().any(|t| t.section == SecKey::Vision);
    if !vision && ckpt.tensors.keys().any(|n| is_encoder(n)) {
        // A text-only params.json may accompany a shard of the published encoder.
        let cfg = super::vision::config(params)?.unwrap_or_else(sparkplug_core::reference::vision::VisionEncoderConfig::nemochonk_nano);
        for (name, _) in cfg.tensor_inventory() {
            assign(&mut names, name, OmittedEncoder)?;
        }
    }
    // Match canonical decimal indices and the four exact names per expert. A W25
    // checkpoint need not contain any of them, so never expand an untrusted count.
    let expert = |name: &str| {
        let (prefix, rest) = name.split_once(".experts.")?;
        let (index, tensor) = rest.split_once('.')?;
        let e = index.parse::<u64>().ok()?;
        if e >= dims.experts || index != e.to_string() || !matches!(tensor, "w1.weight" | "w1.weight_scale" | "w2.weight" | "w2.weight_scale") {
            return None;
        }
        experts.get(prefix).copied()
    };
    // Check both representations before choosing one, even for experts absent from a W25 checkpoint.
    for (name, &how) in &names {
        if let Some(group) = expert(name) {
            return Err(duplicate(name, group, how));
        }
    }
    let (mut read, mut scales, mut replaced, mut draft, mut encoder) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut unknown = Vec::new();
    for name in ckpt.tensors.keys() {
        let Some(how) = names.get(name).copied().or_else(|| expert(name)) else {
            unknown.push(name.as_str());
            continue;
        };
        match how {
            Read => read += 1,
            RequantizedScale => scales += 1,
            ReplacedByW25 => replaced += 1,
            DisabledDraft => draft += 1,
            OmittedEncoder => encoder += 1,
        }
        if how != Read {
            tracing::debug!(tensor = %name, reason = ?how, "checkpoint tensor left out");
        }
    }
    refuse_unread(unknown)?;
    tracing::info!(
        "checkpoint: {read} tensors read, {scales} scales replaced by INT4 quantization, {replaced} expert tensors replaced by W25, \
         {draft} disabled draft tensors and {encoder} encoder tensors left out"
    );
    Ok(if vision { None } else { hybrid_left_out(ckpt) })
}

pub(super) fn is_encoder(name: &str) -> bool {
    HYBRID_VISION.iter().any(|p| name.starts_with(p))
}

/// The encoder summary used by existing text plans and their provenance, after the name check.
pub fn hybrid_left_out(ckpt: &Checkpoint) -> Option<LeftOut> {
    let mut out = LeftOut { what: "the vision encoder and its adapter, left out", prefixes: HYBRID_VISION.to_vec(), tensors: 0, bytes: 0 };
    for (name, e) in &ckpt.tensors {
        if is_encoder(name) {
            out.tensors += 1;
            out.bytes += e.len;
        }
    }
    Some(out).filter(|o| o.tensors > 0)
}

/// Accounts for every tensor of a checkpoint: read, or of a part that is left out (`what`, the
/// tensors whose names start with one of `prefixes`). Anything else is refused by name, for the
/// reason an unknown key is: a weight nobody reads is a part of the model the artifact would
/// silently lack.
pub fn account(
    ckpt: &Checkpoint,
    read: &std::collections::HashSet<String>,
    what: &'static str,
    prefixes: &[&'static str],
) -> Result<Option<LeftOut>, FormatError> {
    let mut out = LeftOut { what, prefixes: prefixes.to_vec(), tensors: 0, bytes: 0 };
    let mut unread: Vec<&str> = vec![];
    for (name, e) in &ckpt.tensors {
        if read.contains(name) {
            continue;
        }
        if prefixes.iter().any(|p| name.starts_with(p)) {
            out.tensors += 1;
            out.bytes += e.len;
        // The rotation's table, which old checkpoints store: derived from the parameters here.
        } else if !name.ends_with("rotary_emb.inv_freq") && name != "rope.freqs" {
            unread.push(name);
        }
    }
    refuse_unread(unread)?;
    Ok(Some(out).filter(|o| o.tensors > 0))
}

pub(super) fn refuse_unread(mut unread: Vec<&str>) -> Result<(), FormatError> {
    if !unread.is_empty() {
        unread.sort_unstable();
        let shown = unread.iter().take(4).copied().collect::<Vec<_>>().join(", ");
        let more = if unread.len() > 4 { format!(" and {} more", unread.len() - 4) } else { String::new() };
        return Err(FormatError::Unsupported(format!(
            "the checkpoint has tensors this converter does not read: {shown}{more}; the artifact would be another model"
        )));
    }
    Ok(())
}

/// The tensor list, in file order, for a recipe. `ckpt` enables the source checks.
pub fn tensors(dims: &Dims, recipe: RecipeId, shortlist_rows: Option<u64>, ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    let list = match (&dims.dense, &dims.qwen4) {
        (Some(dd), _) => dense_tensors(dims, dd, recipe, shortlist_rows, ckpt),
        (_, Some(c)) => qwen4::tensors(dims, c, recipe, shortlist_rows, ckpt),
        _ => hybrid_tensors(dims, recipe, shortlist_rows, ckpt),
    }?;
    // The layout adds them all up, and a file has at most `i64::MAX` bytes.
    let mut total = 0u64;
    for t in &list {
        total = total.saturating_add(t.bytes);
        if total > i64::MAX as u64 {
            return Err(FormatError::Inventory(format!("{}: the tensors up to this one are larger than any file", t.name)));
        }
        // Nothing of a model is empty: rows or columns that are none are a number that its parameters have wrong.
        if t.shape.contains(&0) {
            return Err(FormatError::Inventory(format!("{}: a side of {:?} is 0", t.name, t.shape)));
        }
    }
    Ok(list)
}

pub(super) fn check_shortlist_rows(rows: u64, vocab: u64) -> Result<(), FormatError> {
    if rows == 0 || rows % 256 != 0 || rows > vocab {
        return Err(FormatError::Inventory(format!("shortlist of {rows} rows: must be a positive multiple of 256 and ≤ vocab {vocab}")));
    }
    Ok(())
}

/// The tensor list of a hybrid checkpoint.
fn hybrid_tensors(dims: &Dims, recipe: RecipeId, shortlist_rows: Option<u64>, ckpt: Option<&Checkpoint>) -> Result<Vec<Planned>, FormatError> {
    use TensorRole as R;
    if !matches!(recipe, RecipeId::W25_INT4_MXFP8 | RecipeId::MXFP4) {
        return Err(FormatError::Unsupported(format!(
            "recipe {} has no format for a hybrid checkpoint's experts: it converts with w25-int4-mxfp8 or mxfp4",
            recipe.name()
        )));
    }
    let mut b = Builder { out: Vec::new(), ckpt };
    let (d, v) = (dims.d, dims.vocab);
    let (q, k, vv, o) = dims.gdp_dims()?;
    // A norm's weights, then the three logits of its reader.
    let readout = sum("params.json: dim", &[d, 3])?;
    let t = SecKey::Trunk;
    let mut moe_layers = Vec::new();
    for blk in &dims.blocks {
        let (bi, s) = (blk.index, format!("layers.{}.", blk.sub));
        let n = |r: &str| format!("blk.{bi}.{r}");
        b.raw(n("mixer_norm"), R::ResidMixerNorm, bi, t, &[d], vec![format!("{s}attention_norm.weight")])?;
        b.raw(n("mixer_logits"), R::ResidMixerLogits, bi, t, &[3, 3], Builder::logits(&format!("{s}attention_connection.")))?;
        let a = format!("{s}attention.");
        match blk.mixer {
            Mixer::Gdp => {
                let rows = |of: &[u64]| sum("params.json: the rows of gdp's heads", of);
                let hq = dims.gdp_heads;
                let betas = product("params.json: gdp's heads × num_householder", &[hq, dims.gdp_householder])?;
                b.int4(
                    n("gdp.wqkv_gate"),
                    R::GdpWqkvGate,
                    bi,
                    t,
                    rows(&[q, k, vv, o])?,
                    d,
                    Src::Int4(names(&a, &["wq.weight", "wk.weight", "wv.weight", "wo_gate.weight"])),
                )?;
                b.raw(n("gdp.decay_beta"), R::GdpDecayBeta, bi, t, &[rows(&[hq, betas])?, d], names(&a, &["w_decay.weight", "w_beta.weight"]))?;
                b.raw(n("gdp.conv1d"), R::GdpConv, bi, t, &[rows(&[q, k, vv])?, 4], names(&a, &["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"]))?;
                b.raw(n("gdp.decay"), R::GdpDecayParams, bi, t, &[2, hq], names(&a, &["decay.A_log", "decay.dt_bias"]))?;
                b.raw(n("gdp.o_norm"), R::GdpOnorm, bi, t, &[o], vec![format!("{a}o_norm.weight")])?;
                b.int4(n("gdp.o_proj"), R::GdpOproj, bi, t, d, o, Src::Int4(vec![format!("{a}wo.weight")]))?;
            }
            Mixer::Dsa => dsa(&mut b, dims, &a, bi, t, "blk", true)?,
        }
        match blk.ffn {
            Ffn::None => {}
            Ffn::Dense(f) => {
                let fp = format!("layers.{f}.");
                b.raw(n("ffn_norm"), R::ResidFfnNorm, bi, t, &[d], vec![format!("{fp}ffn_norm.weight")])?;
                b.raw(n("ffn_logits"), R::ResidFfnLogits, bi, t, &[3, 3], Builder::logits(&format!("{fp}ffn_connection.")))?;
                b.int4(n("mlp.w1"), R::MlpW1, bi, t, dims.hidden, d, Src::Int4(vec![format!("{fp}ffn.ffn.w1.weight")]))?;
                b.int4(n("mlp.w2"), R::MlpW2, bi, t, d, dims.hidden, Src::Int4(vec![format!("{fp}ffn.ffn.w2.weight")]))?;
            }
            Ffn::Moe { ordinal } => {
                b.raw(n("ffn_norm"), R::ResidFfnNorm, bi, t, &[d], vec![format!("{s}ffn_norm.weight")])?;
                b.raw(n("ffn_logits"), R::ResidFfnLogits, bi, t, &[3, 3], Builder::logits(&format!("{s}ffn_connection.")))?;
                b.raw(n("moe.shortcut"), R::MoeShortcut, bi, t, &[readout], names(&s, &["shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit"]))?;
                moe_dense(&mut b, dims, &s, bi, t, &n)?;
                moe_layers.push((bi, blk.sub, ordinal));
            }
        }
    }
    b.raw("final.norm".into(), R::FinalNorm, LAYER_GLOBAL, t, &[readout], vec!["norm.weight".into(), "wide_residual_readout.read_logit".into()])?;

    // HEAD
    b.int4("head.lm".into(), R::HeadInt4, LAYER_GLOBAL, SecKey::Head, v, d, Src::Int4(vec!["output.weight".into()]))?;
    q2_screen(&mut b, v, d)?;

    // EMBED
    b.raw("embed.tok".into(), R::EmbedTok, LAYER_GLOBAL, SecKey::Embed, &[v, d], vec!["tok_embeddings.weight".into()])?;

    // MTP
    if dims.has_mtp {
        let (m, ml, sec) = ("mtp_layers.0.", dims.mtp_layer(), SecKey::Mtp);
        b.raw(
            "mtp.norms".into(),
            R::MtpNorms,
            ml,
            sec,
            &[6, d],
            vec![
                "mtp_norm_e.weight".into(),
                "mtp_norm_h.weight".into(),
                format!("{m}attention_norm.weight"),
                format!("{m}ffn_norm.weight"),
                format!("{m}shortcut_moe_pre_norm.weight"),
                "mtp_norm.weight".into(),
            ],
        )?;
        b.int4("mtp.eagle".into(), R::MtpEagle, ml, sec, d, product("mtp.eagle", &[2, d])?, Src::Int4(vec!["mtp_linear.weight".into()]))?;
        dsa(&mut b, dims, &format!("{m}attention."), ml, sec, "mtp", false)?;
        let n = |r: &str| format!("mtp.{r}");
        moe_dense(&mut b, dims, m, ml, sec, &n)?;
        if let Some(rows) = shortlist_rows {
            check_shortlist_rows(rows, v)?;
            b.int4("mtp.draft_head".into(), R::MtpDraftHead, ml, sec, rows, d, Src::DraftHead)?;
            let mut s = Builder::base("mtp.shortlist_ids".into(), R::MtpShortlistIds, ml, TensorFormat::RawU32, &[rows], sec, rows * 4, Src::Shortlist);
            s.stride = rows * 4;
            b.push(s);
        }
        b.experts("mtp.moe.experts".into(), ml, sec, dims, TensorFormat::Mxfp4, Src::Mxfp4("mtp_layers.0".into()))?;
    }

    // EXPERTS, one section per latent MoE
    for (bi, sub, ordinal) in moe_layers {
        let sec = SecKey::Experts(bi);
        let name = format!("blk.{bi}.moe.experts");
        if recipe == RecipeId::W25_INT4_MXFP8 {
            b.experts(name, bi, sec, dims, TensorFormat::W25Q2, Src::W25(ordinal as usize))?;
        } else {
            b.experts(name, bi, sec, dims, TensorFormat::Mxfp4, Src::Mxfp4(format!("layers.{sub}")))?;
        }
    }
    Ok(b.out)
}

fn dsa(b: &mut Builder, dims: &Dims, a: &str, layer: u16, sec: SecKey, prefix: &str, trunk: bool) -> Result<(), FormatError> {
    use TensorRole as R;
    let (d, ih, id) = (dims.d, dims.idx_heads, dims.idx_dim);
    let n = |r: &str| if trunk { format!("blk.{layer}.{r}") } else { format!("{prefix}.{r}") };
    let qkv = sum("params.json: the rows of the heads", &[dims.dsa_q, dims.dsa_kv, dims.dsa_kv])?;
    let idx_q = product("params.json: dsa.n_heads × dsa.head_dim", &[ih, id])?;
    b.mxfp8(n("dsa.qkv_proj"), R::DsaQkv, layer, sec, qkv, d, Src::Mxfp8Scaled(names(a, &["wq", "wk", "wv"])))?;
    b.mxfp8(n("dsa.o_proj"), R::DsaOproj, layer, sec, d, dims.dsa_q, Src::Mxfp8Scaled(vec![format!("{a}wo")]))?;
    b.mxfp8(n("dsa.indexer.wq_b"), R::DsaIdxWq, layer, sec, idx_q, d, Src::Mxfp8Scaled(vec![format!("{a}indexer.wq_b")]))?;
    b.raw(
        n("dsa.indexer.wk_wp"),
        R::DsaIdxWkWp,
        layer,
        sec,
        &[sum("params.json: dsa.head_dim + dsa.n_heads", &[id, ih])?, d],
        names(a, &["indexer.wk.weight", "indexer.weights_proj.weight"]),
    )?;
    if trunk {
        b.raw(n("dsa.indexer.q_norm"), R::DsaIdxQnorm, layer, sec, &[2, d], names(a, &["indexer.q_input_norm.weight", "indexer.q_input_norm.bias"]))?;
        b.raw(n("dsa.indexer.k_norm"), R::DsaIdxKnorm, layer, sec, &[2, id], names(a, &["indexer.k_norm.weight", "indexer.k_norm.bias"]))?;
    } else {
        // Row 0: q_input_norm.weight ‖ k_norm.weight; row 1: the biases.
        b.raw(
            n("dsa.indexer.norms"),
            R::MtpIdxNorms,
            layer,
            sec,
            &[2, sum("params.json: dim + dsa.head_dim", &[d, id])?],
            names(a, &["indexer.q_input_norm.weight", "indexer.k_norm.weight", "indexer.q_input_norm.bias", "indexer.k_norm.bias"]),
        )?;
    }
    Ok(())
}

fn moe_dense(b: &mut Builder, dims: &Dims, s: &str, layer: u16, sec: SecKey, n: &dyn Fn(&str) -> String) -> Result<(), FormatError> {
    use TensorRole as R;
    let (d, e, hid, lat) = (dims.d, dims.experts, dims.expert_hidden, dims.expert_latent);
    b.raw(n("moe.gate"), R::MoeGate, layer, sec, &[e, d], vec![format!("{s}gate.weight")])?;
    b.raw_f32(n("moe.router_biases"), R::MoeRouterBias, layer, sec, e, format!("{s}router_biases"))?;
    b.mxfp8(n("moe.latent_down"), R::MoeLatentDown, layer, sec, lat, d, Src::Mxfp8Online(format!("{s}routed_expert_down_proj.weight")))?;
    b.raw(n("moe.latent_norm"), R::MoeLatentNorm, layer, sec, &[lat], vec![format!("{s}routed_expert_norm.weight")])?;
    b.mxfp8(n("moe.latent_up"), R::MoeLatentUp, layer, sec, d, lat, Src::Mxfp8Online(format!("{s}routed_expert_up_proj.weight")))?;
    b.int4(n("moe.shared.w1"), R::MoeSharedW1, layer, sec, hid, d, Src::Int4(vec![format!("{s}shared_experts.w1.weight")]))?;
    b.int4(n("moe.shared.w2"), R::MoeSharedW2, layer, sec, d, hid, Src::Int4(vec![format!("{s}shared_experts.w2.weight")]))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::convert::vision::{add, AddVision};
    use crate::convert::{dry_run, ConvertOptions};
    use crate::fixture::{self, vision as fx};

    const SEED: u64 = 7;

    const REAL_PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn hybrid_source_assignments_are_unique_even_without_a_header() {
        let dir = tempfile::tempdir().unwrap();
        let (paths, _) = crate::fixture::vision::write_checkpoint(dir.path(), 7).unwrap();
        let params = crate::fixture::vision::params_json();
        let dims = Dims::from_params(params.as_bytes()).unwrap();
        let mut ckpt = Checkpoint::open(&paths.checkpoint).unwrap();
        let prefix = format!("layers.{}", dims.moe_sublayers()[0]);
        let expert = format!("{prefix}.experts.{}.w2.weight_scale", dims.experts - 1);
        assert!(ckpt.tensors.remove(&expert).is_some());
        let mut plan = tensors(&dims, RecipeId::W25_INT4_MXFP8, None, None).unwrap();
        let account = |p: &[Planned]| account_hybrid(&dims, params.as_bytes(), p, &ckpt);
        account(&plan).unwrap();
        let mut refuse = |src, key: &str, issue: &str| {
            plan.push(Planned { src, ..plan[0].clone() });
            let err = account(&plan).unwrap_err();
            assert!(matches!(&err, FormatError::Inventory(m) if m.contains(key) && m.contains(issue)), "{err}");
            plan.pop();
        };
        refuse(Src::Raw(vec!["mtp_norm_e.weight".into()]), "mtp_norm_e.weight", "repeated");
        refuse(Src::Raw(vec!["mtp_linear.qscale_weight".into()]), "mtp_linear.qscale_weight", "conflicting");
        refuse(Src::Raw(vec!["vision_encoder.patch_conv.weight".into()]), "vision_encoder.patch_conv.weight", "conflicting");
        refuse(Src::W25(0), &prefix, "repeated");
        refuse(Src::Mxfp4(prefix.clone()), &prefix, "conflicting");
        refuse(Src::Raw(vec![expert.clone()]), &expert, "conflicting");
    }

    fn from(base: &Path, checkpoint: &Path, output: &Path) -> AddVision {
        AddVision {
            base: base.into(),
            checkpoint: checkpoint.into(),
            output: output.into(),
            threads: Some(2),
            force: false,
            verify: true,
            reproducible: true,
            git_sha: "unknown".into(),
        }
    }

    fn extra(dir: &Path, name: &str) {
        let shard = crate::convert::safetensors::encode(&[(name.into(), "F32", vec![1], vec![0; 4])]);
        std::fs::write(dir.join("consolidated-extra.safetensors"), shard).unwrap();
    }

    #[test]
    fn unknown_hybrid_sources_are_refused_before_staging() {
        let dir = tempfile::tempdir().unwrap();
        let (paths, _) = fx::write_checkpoint(dir.path(), SEED).unwrap();
        let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("bad.splug"));
        for recipe in [RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
            o.recipe = recipe;
            o.w25 = (recipe == RecipeId::W25_INT4_MXFP8).then(|| paths.w25.clone());
            for vision in [false, true] {
                o.vision = vision;
                for name in [
                    "layers.0.unknown.weight",
                    "mtp_layers.0.unknown.weight",
                    "vision_encoder.transformer.layers.2.attention.wq.weight",
                    "patch_merger.extra.weight",
                    "layers.1.ffn.ffn.w3.qscale_weight",
                    "layers.0.attention.wq.qscale_weight",
                    "layers.2.experts.8.w1.weight",
                    "layers.2.experts.00.w1.weight",
                    "layers.2.experts.0.w2.weight_scale.extra",
                    "mtp_layers.0.experts.0.w3.weight",
                    "layers.2.rotary_emb.inv_freq",
                ] {
                    extra(&paths.checkpoint, name);
                    let refused = |e| assert!(matches!(&e, FormatError::Unsupported(m) if m.contains(name)), "{name}: {e}");
                    refused(dry_run(&o).err().unwrap_or_else(|| panic!("accepted {name}")));
                    let r = crate::convert::write::stage_with_plan(&o, |_| panic!("passed inventory: {name}"));
                    refused(r.err().unwrap());
                    assert!(!o.output.exists());
                }
                for name in ["layers.1.ffn.ffn.w1.qscale_weight", "layers.2.shared_experts.w2.qscale_weight", "mtp_linear.qscale_weight"] {
                    extra(&paths.checkpoint, name);
                    dry_run(&o).unwrap();
                }
            }
        }
    }

    #[test]
    fn vision_from_checks_only_encoder_names() {
        let dir = tempfile::tempdir().unwrap();
        let (alone, base) = fx::build_artifact(dir.path(), SEED, false).unwrap();
        let o = from(&base.output, &alone, &dir.path().join("added.splug"));
        for prefix in crate::convert::inventory::HYBRID_VISION {
            let name = format!("{prefix}unknown.weight");
            extra(&alone, &name);
            assert!(matches!(add(&o), Err(FormatError::Unsupported(m)) if m.contains(&name)), "{name}");
            assert!(!o.output.exists());
        }
        extra(&alone, "layers.0.unrelated.weight");
        add(&o).unwrap();
    }

    #[test]
    fn disabled_parts_do_not_admit_unknown_names() {
        let dir = tempfile::tempdir().unwrap();
        let paths = fixture::write_checkpoint(dir.path(), SEED).unwrap();
        let mut params: serde_json::Value = serde_json::from_str(&fixture::params_json()).unwrap();
        params["mtp"]["n_layers"] = 0.into();
        std::fs::write(paths.checkpoint.join("params.json"), params.to_string()).unwrap();
        let o = ConvertOptions::new(&paths.checkpoint, dir.path().join("bad.splug"));
        for name in ["mtp_layers.0.extra.weight", "mtp_linear.qscale_weight", "vision_encoder.extra.weight"] {
            extra(&paths.checkpoint, name);
            assert!(matches!(dry_run(&o), Err(FormatError::Unsupported(m)) if m.contains(name)), "{name}");
        }
    }

    #[test]
    fn sublayer_to_block_map_matches_the_spec() {
        // WEIGHT_FORMAT.md §4.2.
        let b = parse_pattern(REAL_PATTERN).unwrap();
        assert_eq!(b.len(), 40);
        let dsa: Vec<u16> = b.iter().filter(|x| x.mixer == Mixer::Dsa).map(|x| x.index).collect();
        assert_eq!(dsa, vec![3, 7, 12, 17, 22, 27, 32, 36]);
        let dsa_sub: Vec<u32> = b.iter().filter(|x| x.mixer == Mixer::Dsa).map(|x| x.sub).collect();
        assert_eq!(dsa_sub, vec![5, 12, 21, 30, 39, 48, 57, 64]);
        let dense: Vec<u16> = b.iter().filter(|x| matches!(x.ffn, Ffn::Dense(_))).map(|x| x.index).collect();
        assert_eq!(dense, vec![0, 1, 38, 39]);
        let none: Vec<u16> = b.iter().filter(|x| x.ffn == Ffn::None).map(|x| x.index).collect();
        assert_eq!(none, vec![2, 6, 11, 16, 21, 26, 31, 35]);
        let moe: Vec<u32> = b.iter().filter(|x| matches!(x.ffn, Ffn::Moe { .. })).map(|x| x.sub).collect();
        assert_eq!(moe, vec![5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]);
        assert!(parse_pattern("-M").is_err() && parse_pattern("M--").is_err() && parse_pattern("MX").is_err());
    }
}

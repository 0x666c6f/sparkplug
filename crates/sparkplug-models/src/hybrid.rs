//! `HybridArch`: the GDP / DSA / latent-MoE hybrid as a program over K01–K14
//! (ARCHITECTURE.md §3.2, CUDA_KERNELS.md §4).
//!
//! One implementation serves NemoChonk-Nano and the tiny fixture: the block structure and the
//! dimensions come from the artifact's `params.json`, so both architectures run the same program, and
//! an artifact without one of the tensors they call for does not open.
//!
//! M2 adds the windows of `1 + K` rows, the MTP drafter ([`MtpPlan`]: one DSA + latent-MoE block
//! behind the trunk, with its own KV layer and a draft head over a shortlist), the Q2 screen of
//! the LM head, and step programs over several decoding slots: the windows of all entries go
//! through the weights together, and the kernels that touch a slot's state find it by entry
//! (`SPK_MAX_ENTRIES`).
use std::sync::Arc;

use serde_json::Value;
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::layouts::{int4_stride, mxfp8_stride, q2_gather_rows};
use sparkplug_core::numerics::{bf16_slice_to_f32, sigmoid};
use sparkplug_core::reference::k13::{DRAFT_SCREEN_BLOCKS, DRAFT_SCREEN_CAP, DRAFT_SCREEN_MAX_D, DRAFT_SCREEN_MAX_VOCAB};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};

use crate::check_tensors;

/// The largest context any hybrid model is served at in M0.
pub const MAX_CONTEXT_CAP: u32 = 524_288;
/// Ring entries per slot of the default windows (version 1's): the state before a step, and the
/// state after each of the `1 + K` rows of its window (K ≤ 2). [`HybridArch::with_window`] sets
/// longer windows over a longer ring.
pub const RING_ENTRIES: u8 = WindowLimits::V1.ring_entries;
/// The most candidates per row the Q2 screen hands to the exact rescore (scratch is sized for it).
pub const SCREEN_CAP: u32 = 512;
/// Candidates the screen keeps whatever the margin (CUDA_KERNELS.md K13).
pub const SCREEN_MIN_RANK: u32 = 16;

/// The mixer of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated delta-product; `ordinal` among the GDP mixers (its record in a ring entry).
    Gdp { ordinal: u32 },
    /// DeepSeek sparse attention; `kv_layer` among the DSA mixers.
    Dsa { kv_layer: u32 },
}

/// The FFN of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockPlan {
    pub index: u16,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

/// The MTP drafter of an artifact: one block (DSA attention, then a latent MoE that is never
/// pruned) fed by the `eagle` projection of a token embedding and a hidden vector, and a draft head
/// over a shortlist of the vocabulary.
///
/// The row at position `q` pairs the trunk's final readout at `q` with the embedding of the token
/// at `q + 1`, and its draft is the token at `q + 2`. A further draft pairs the previous pass's
/// output after `mtp_norm` — what the draft head read, as the first pass pairs what the LM head
/// read — with the embedding of the previous draft, one position later (M2_NOTES.md §3: measured
/// against pairing the output before the norm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPlan {
    /// The `layer` value of its tensors: the number of trunk blocks.
    pub layer: u16,
    /// Its KV layer, after those of the trunk's DSA mixers.
    pub kv_layer: u32,
    /// Rows of the draft head.
    pub shortlist: u32,
}

/// The first two HF layer outputs are the next blocks' mixer reads. The
/// third is always the final readout. A graft can choose custom layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TapPlan {
    mixer_blocks: [usize; 2],
    format: TensorFormat,
}

impl TapPlan {
    fn load(store: &dyn WeightStore, layer: u16, d: u32) -> Result<Option<Self>, ArchError> {
        use TensorRole::{MtpFc3Tap, MtpTaps};
        let mut found = [false; 2];
        for t in store.tensors() {
            let i = match t.role() {
                Some(MtpFc3Tap) => 0,
                Some(MtpTaps) => 1,
                _ => continue,
            };
            if t.layer != layer || found[i] {
                return Err(ArchError::BadShape(format!("{}: expected one {:?} at MTP layer {layer}", t.name, t.role())));
            }
            found[i] = true;
        }
        match found {
            [false, false] => return Ok(None),
            [true, true] => (),
            _ => return Err(ArchError::MissingTensor(format!("MtpFc3Tap and MtpTaps must occur together at layer {layer}"))),
        }
        let taps = store.tensor(MtpTaps, Some(layer))?;
        if taps.desc.format() != Some(TensorFormat::RawU32) || taps.desc.dims() != [3] || taps.host.len() != 12 {
            return Err(ArchError::BadShape("MtpTaps must be RAW_U32 [3]".into()));
        }
        let [a, b, last] = [0, 4, 8].map(|i| u32::from_le_bytes(taps.host[i..i + 4].try_into().unwrap()));
        if !(a < b && b < last && last == u32::from(layer) - 1) {
            return Err(ArchError::BadShape(format!("MtpTaps [{a}, {b}, {last}]: expected two increasing layers followed by final layer {}", layer - 1)));
        }
        let fc = store.tensor(MtpFc3Tap, Some(layer))?.desc;
        let k = d.checked_mul(3).filter(|&k| k > 0).ok_or_else(|| ArchError::BadShape(format!("MtpFc3Tap: invalid hidden width {d}")))?;
        let format = fc.format().ok_or_else(|| ArchError::BadShape(format!("MtpFc3Tap: unknown format {}", fc.format)))?;
        let bytes = match format {
            TensorFormat::RawBf16 => 2 * u64::from(d) * u64::from(k),
            TensorFormat::Int4G32T16 | TensorFormat::Mxfp8T16 if d % 32 == 0 => {
                let stride = if format == TensorFormat::Int4G32T16 { int4_stride(k.into()) } else { mxfp8_stride(k.into()) };
                if fc.stride_bytes != stride || fc.tile_rows != 16 || fc.group != 32 {
                    return Err(ArchError::BadShape("MtpFc3Tap: invalid tile layout".into()));
                }
                u64::from(d / 16) * stride
            }
            _ => return Err(ArchError::BadShape("MtpFc3Tap requires RAW_BF16, INT4G32_T16 or MXFP8_T16".into())),
        };
        if fc.dims() != [d, k] || fc.bytes != bytes {
            return Err(ArchError::BadShape(format!("MtpFc3Tap: expected [{d}, {k}], {bytes} bytes")));
        }
        Ok(Some(Self { mixer_blocks: [a as usize + 1, b as usize + 1], format }))
    }
}

/// Dimensions of the hybrid, from `params.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridDims {
    pub d_model: u32,
    pub vocab: u32,
    pub eps: f32,
    pub clamp: f32,
    pub max_context: u32,
    pub hidden: u32,
    pub attn_heads: u32,
    pub head_dim: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub idx_topk: u32,
    pub gdp: GdpGeom,
    pub experts: u32,
    pub top_k: u32,
    pub routed_scale: f32,
    pub expert_hidden: u32,
    pub expert_latent: u32,
}

impl HybridDims {
    pub fn from_params(json: &[u8]) -> Result<HybridDims, ArchError> {
        let v: Value = serde_json::from_slice(json).map_err(|e| ArchError::BadShape(format!("params.json: {e}")))?;
        let at = |path: &str| -> &Value {
            let mut x = &v;
            for k in path.split('.') {
                x = &x[k];
            }
            x
        };
        let int = |path: &str| -> Result<u32, ArchError> {
            at(path).as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ArchError::BadShape(format!("params.json: missing integer {path}")))
        };
        let float = |path: &str, default: f64| -> f32 { at(path).as_f64().unwrap_or(default) as f32 };
        if int("n_kv_heads")? != 1 {
            return Err(ArchError::Unsupported("DSA with more than one KV head".into()));
        }
        if int("gdp.n_qk_heads")? != int("gdp.n_v_heads")? {
            return Err(ArchError::Unsupported("GDP with different q/k and v head counts".into()));
        }
        let max_pos = at("max_position_embeddings").as_u64().unwrap_or(MAX_CONTEXT_CAP as u64);
        Ok(HybridDims {
            d_model: int("dim")?,
            vocab: int("vocab_size")?,
            eps: float("norm_eps", 1e-5),
            clamp: float("squared_relu_tanh_clamp_scale", 16.0),
            max_context: max_pos.min(MAX_CONTEXT_CAP as u64) as u32,
            hidden: int("hidden_dim")?,
            attn_heads: int("n_heads")?,
            head_dim: int("head_dim")?,
            idx_heads: int("dsa.n_heads")?,
            idx_dim: int("dsa.head_dim")?,
            idx_topk: int("dsa.topk")?,
            gdp: GdpGeom {
                heads: int("gdp.n_qk_heads")?,
                key_dim: int("gdp.qk_head_dim")?,
                value_dim: int("gdp.v_head_dim")?,
                householder: int("gdp.num_householder")?,
            },
            experts: int("moe.num_experts")?,
            top_k: int("moe.num_experts_per_tok")?,
            routed_scale: float("moe.routed_scale", 1.0),
            expert_hidden: int("moe.expert_hidden_dim")?,
            expert_latent: int("moe.expert_latent_dim")?,
        })
    }
}

/// The blocks of `hybrid_layer_pattern`, one character per sublayer of the checkpoint
/// (WEIGHT_FORMAT.md §4.2): `M` a GDP mixer or `*` a DSA mixer, then the block's FFN if it has one,
/// `-` a dense MLP or `E` a latent MoE.
fn blocks_from_params(json: &[u8]) -> Result<Vec<BlockPlan>, ArchError> {
    let v: Value = serde_json::from_slice(json).map_err(|e| ArchError::BadShape(format!("params.json: {e}")))?;
    let pattern = v["hybrid_layer_pattern"].as_str().ok_or_else(|| ArchError::BadShape("params.json: no hybrid_layer_pattern".into()))?;
    let (mut blocks, mut gdp, mut dsa) = (Vec::<BlockPlan>::new(), 0, 0);
    for (i, c) in pattern.chars().enumerate() {
        let mixer = match c {
            'M' => {
                gdp += 1;
                MixerKind::Gdp { ordinal: gdp - 1 }
            }
            '*' => {
                dsa += 1;
                MixerKind::Dsa { kv_layer: dsa - 1 }
            }
            '-' | 'E' => {
                let block = blocks.last_mut().filter(|b| b.ffn == FfnKind::None);
                let block = block.ok_or_else(|| ArchError::BadShape(format!("params.json: pattern {pattern:?}: an FFN at {i} without a mixer")))?;
                block.ffn = if c == '-' { FfnKind::Dense } else { FfnKind::Moe };
                continue;
            }
            _ => return Err(ArchError::Unsupported(format!("params.json: pattern {pattern:?}: unknown sublayer {c:?}"))),
        };
        blocks.push(BlockPlan { index: blocks.len() as u16, mixer, ffn: FfnKind::None });
    }
    if blocks.is_empty() || blocks.len() >= LAYER_GLOBAL as usize {
        return Err(ArchError::BadShape(format!("params.json: a pattern of {} blocks", blocks.len())));
    }
    Ok(blocks)
}

/// Adaptive routing configuration as the program applies it.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    pub pruning: bool,
    pub min_k: u32,
    pub cum_mass: f32,
    pub unpruned_blocks: Vec<u16>,
}

impl Routing {
    /// Every route kept (the tiny fixture; the MTP block always).
    pub fn unpruned() -> Routing {
        Routing { pruning: false, min_k: 0, cum_mass: 1.0, unpruned_blocks: vec![] }
    }
    pub fn from_config(c: &RouterConfig) -> Routing {
        Routing { pruning: c.pruning, min_k: c.min_k, cum_mass: c.cum_mass, unpruned_blocks: c.unpruned_blocks.clone() }
    }
    fn prunes(&self, block: u16) -> bool {
        self.pruning && !self.unpruned_blocks.contains(&block)
    }
}

/// The hybrid architecture.
#[derive(Debug, Clone)]
pub struct HybridArch {
    id: ArchId,
    spec: ArchSpec,
    pub dims: HybridDims,
    pub blocks: Vec<BlockPlan>,
    pub routing: Routing,
    /// The drafter, when the artifact carries all of it.
    pub mtp: Option<MtpPlan>,
    taps: Option<TapPlan>,
    /// The artifact carries the Q2 screen of the LM head.
    pub screen: bool,
    /// The trunk's experts are W25.
    pub w25: bool,
    /// The windows a step runs and the state ring they need.
    window: WindowLimits,
}

impl HybridArch {
    /// Reads the block structure and the dimensions from the store's params, and checks that every
    /// tensor they call for is there. What a conversion leaves out by choice is read off the
    /// inventory: the Q2 screen, and the draft head with its shortlist (`convert --shortlist`),
    /// without which the model runs at K = 0. Half of either is an error.
    pub fn from_store(store: &dyn WeightStore, routing: Routing) -> Result<HybridArch, ArchError> {
        let params = store.metadata(MetaKind::Params).ok_or_else(|| ArchError::MissingTensor("params.json metadata".into()))?;
        let dims = HybridDims::from_params(params)?;
        let blocks = blocks_from_params(params)?;
        let dsa = blocks.iter().filter(|b| matches!(b.mixer, MixerKind::Dsa { .. })).count() as u32;
        if dsa > 16 {
            return Err(ArchError::Unsupported(format!("{dsa} DSA layers (at most 16)")));
        }
        // The drafter's tensors carry the layer value after the last block. Without a KV layer left
        // for it, the model runs at K = 0 too.
        let ml = blocks.len() as u16;
        let taps = TapPlan::load(store, ml, dims.d_model)?;
        let drafts = [TensorRole::MtpDraftHead, TensorRole::MtpShortlistIds].into_iter().find_map(|r| store.tensor(r, Some(ml)).ok());
        let mtp = drafts.filter(|_| dsa < 16).map(|t| MtpPlan { layer: ml, kv_layer: dsa, shortlist: t.desc.shape[0] });
        let screen = [TensorRole::HeadQ2Codes, TensorRole::HeadQ2Params].into_iter().any(|r| store.tensor(r, None).is_ok());
        let id = store.arch_id();
        // Version 1's windows: the MTP drafter's two drafts, or row 0 alone without it.
        let window = WindowLimits { max_k: if mtp.is_some() { WindowLimits::V1.max_k } else { 0 }, ..WindowLimits::V1 };
        let spec = ArchSpec {
            name: id.name(),
            vocab_size: dims.vocab,
            d_model: dims.d_model,
            n_blocks: blocks.len() as u16,
            max_context: dims.max_context,
            max_k: window.max_k,
            max_window_k: window.max_k,
            bos: 1,
            eos: 2,
            dialect: ChatDialect::MistralV15,
        };
        let moe = blocks.iter().find(|b| b.ffn == FfnKind::Moe).and_then(|b| store.tensor(TensorRole::MoeExperts, Some(b.index)).ok());
        let w25 = moe.is_some_and(|t| t.desc.format() == Some(TensorFormat::W25Q2));
        let arch = HybridArch { id, spec, dims, blocks, routing, mtp, taps, screen, w25, window };
        check_tensors(&arch, store)?;
        Ok(arch)
    }

    /// The architecture with windows of up to `w.max_k` drafts over a state ring of
    /// `w.ring_entries` entries, for the drafts of the MTP drafter and for the host's
    /// (`engine::HostDrafter`, docs/V2_SPEC_TREE.md §7.1). Without an MTP drafter only the host
    /// fills them, and K stays 0.
    pub fn with_window(mut self, w: WindowLimits) -> HybridArch {
        self.spec.max_k = if self.mtp.is_some() { w.max_k } else { 0 };
        self.spec.max_window_k = w.max_k;
        self.window = w;
        self
    }

    /// The windows a step runs and the state ring they need.
    pub fn window(&self) -> WindowLimits {
        self.window
    }

    fn n_gdp(&self) -> u32 {
        self.blocks.iter().filter(|b| matches!(b.mixer, MixerKind::Gdp { .. })).count() as u32
    }
    fn n_dsa(&self) -> u32 {
        self.blocks.iter().filter(|b| matches!(b.mixer, MixerKind::Dsa { .. })).count() as u32
    }
    fn has_ffn(&self, f: FfnKind) -> bool {
        self.blocks.iter().any(|b| b.ffn == f)
    }
    /// KV layers of a slot: the trunk's DSA mixers, then the drafter's.
    fn kv_layers(&self) -> u32 {
        self.n_dsa() + self.mtp.is_some() as u32
    }
}

/// Rows of the indexer-score scratch (`idx_scores`).
const SCORE_ROWS: u32 = 256;
/// Rows the attention scratch (`attn_parts`) lets K12 split over one block per 32 selected
/// positions, at least: a whole window, whose rows K12 sums as it sums one alone. A pass of more
/// rows gets fewer blocks per row.
const PART_ROWS: u32 = WindowLimits::MAX_ROWS;
/// Rows per entry of `mtp_row`.
const MTP_ROWS: u32 = 5;
const BF16: u64 = 2;
const F32: u64 = 4;

/// The rows of the largest step program: every entry's window, or as many rows of long ones as a
/// program has.
fn most_step_rows(limits: &Limits) -> u32 {
    let window = limits.max_step_rows.max(1);
    (limits.max_step_entries.max(1) * window).min(limits.max_program_rows.max(window))
}

impl ModelArch for HybridArch {
    fn id(&self) -> ArchId {
        self.id
    }

    fn spec(&self) -> &ArchSpec {
        &self.spec
    }

    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq> {
        use TensorFormat::*;
        use TensorRole as R;
        let d = &self.dims;
        let g = d.gdp;
        let req = |role, layer: Option<u16>, format, shape: &[u32]| TensorReq { role, layer, format, shape: shape.to_vec() };
        // What a DSA mixer and a latent MoE need, in a trunk block or in the drafter's.
        let dsa = |l: Option<u16>| {
            vec![
                req(R::DsaQkv, l, Mxfp8T16, &[(d.attn_heads + 2) * d.head_dim, d.d_model]),
                req(R::DsaOproj, l, Mxfp8T16, &[d.d_model, d.attn_heads * d.head_dim]),
                req(R::DsaIdxWq, l, Mxfp8T16, &[d.idx_heads * d.idx_dim, d.d_model]),
                req(R::DsaIdxWkWp, l, RawBf16, &[d.idx_dim + d.idx_heads, d.d_model]),
            ]
        };
        let moe = |l: Option<u16>, experts: TensorFormat| {
            vec![
                req(R::MoeGate, l, RawBf16, &[d.experts, d.d_model]),
                req(R::MoeRouterBias, l, RawF32, &[d.experts]),
                req(R::MoeLatentDown, l, Mxfp8T16, &[d.expert_latent, d.d_model]),
                req(R::MoeLatentNorm, l, RawBf16, &[d.expert_latent]),
                req(R::MoeLatentUp, l, Mxfp8T16, &[d.d_model, d.expert_latent]),
                req(R::MoeSharedW1, l, Int4G32T16, &[d.expert_hidden, d.d_model]),
                req(R::MoeSharedW2, l, Int4G32T16, &[d.d_model, d.expert_hidden]),
                req(R::MoeExperts, l, experts, &[d.experts, d.expert_hidden, d.expert_latent]),
            ]
        };
        let mut out = vec![
            req(R::EmbedTok, None, RawBf16, &[d.vocab, d.d_model]),
            req(R::FinalNorm, None, RawBf16, &[d.d_model + 3]),
            req(R::HeadInt4, None, Int4G32T16, &[d.vocab, d.d_model]),
        ];
        for b in &self.blocks {
            let l = Some(b.index);
            out.push(req(R::ResidMixerNorm, l, RawBf16, &[d.d_model]));
            out.push(req(R::ResidMixerLogits, l, RawBf16, &[3, 3]));
            match b.mixer {
                MixerKind::Gdp { .. } => {
                    out.push(req(R::GdpWqkvGate, l, Int4G32T16, &[g.conv_channels() + g.o_dim(), d.d_model]));
                    out.push(req(R::GdpDecayBeta, l, RawBf16, &[g.heads * (1 + g.householder), d.d_model]));
                    out.push(req(R::GdpConv, l, RawBf16, &[g.conv_channels(), 4]));
                    out.push(req(R::GdpDecayParams, l, RawBf16, &[2, g.heads]));
                    out.push(req(R::GdpOnorm, l, RawBf16, &[g.o_dim()]));
                    out.push(req(R::GdpOproj, l, Int4G32T16, &[d.d_model, g.o_dim()]));
                }
                MixerKind::Dsa { .. } => {
                    out.extend(dsa(l));
                    out.push(req(R::DsaIdxQnorm, l, RawBf16, &[2, d.d_model]));
                    out.push(req(R::DsaIdxKnorm, l, RawBf16, &[2, d.idx_dim]));
                }
            }
            if b.ffn != FfnKind::None {
                out.push(req(R::ResidFfnNorm, l, RawBf16, &[d.d_model]));
                out.push(req(R::ResidFfnLogits, l, RawBf16, &[3, 3]));
            }
            match b.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    out.push(req(R::MlpW1, l, Int4G32T16, &[d.hidden, d.d_model]));
                    out.push(req(R::MlpW2, l, Int4G32T16, &[d.d_model, d.hidden]));
                }
                FfnKind::Moe => {
                    let expert_format = if recipe == RecipeId::MXFP4 { Mxfp4 } else { W25Q2 };
                    out.push(req(R::MoeShortcut, l, RawBf16, &[d.d_model + 3]));
                    out.extend(moe(l, expert_format));
                }
            }
        }
        if let Some(m) = self.mtp {
            // The drafter's experts are MXFP4 in every recipe.
            let l = Some(m.layer);
            out.push(req(R::MtpNorms, l, RawBf16, &[6, d.d_model]));
            out.push(req(R::MtpEagle, l, Int4G32T16, &[d.d_model, 2 * d.d_model]));
            out.extend(dsa(l));
            out.push(req(R::MtpIdxNorms, l, RawBf16, &[2, d.d_model + d.idx_dim]));
            out.extend(moe(l, Mxfp4));
            out.push(req(R::MtpDraftHead, l, Int4G32T16, &[m.shortlist, d.d_model]));
            out.push(req(R::MtpShortlistIds, l, RawU32, &[m.shortlist]));
        }
        if let Some(taps) = self.taps {
            let l = Some(self.spec.n_blocks);
            out.push(req(R::MtpTaps, l, RawU32, &[3]));
            out.push(req(R::MtpFc3Tap, l, taps.format, &[d.d_model, 3 * d.d_model]));
        }
        if self.screen {
            let (tiles, groups) = (d.vocab / 16, d.d_model / 64);
            out.push(req(R::HeadQ2Codes, None, Q2G64Codes, &[tiles, groups, 64]));
            out.push(req(R::HeadQ2Params, None, Q2G64Params, &[tiles, groups, 16, 2]));
        }
        out
    }

    fn state_geometry(&self) -> StateGeometry {
        StateGeometry {
            kv_layers: self.kv_layers() as u16,
            kv_row_bytes: kv_row_bytes(self.dims.head_dim),
            index_key_bytes: index_key_bytes(self.dims.idx_dim),
            recurrent_bytes: self.n_gdp() as u64 * self.dims.gdp.state_bytes(),
            checkpoint_grid: 64,
            ring_entries: self.window.ring_entries,
        }
    }

    fn max_step_entries(&self) -> u32 {
        SPK_MAX_BATCH
    }

    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
        let d = &self.dims;
        let entries = limits.max_step_entries.max(1);
        let all_rows = most_step_rows(limits);
        let m = limits.max_prefill_rows.max(all_rows) as u64;
        let dm = d.d_model as u64;
        let mut b: Vec<(String, u64)> = vec![];
        let mut add = |name: &str, bytes: u64| b.push((name.to_string(), bytes.max(16)));
        add("streams", m * 3 * dm * BF16);
        add("xa", m * dm * BF16);
        add("xb", m * dm * BF16);
        add("upd", m * dm * BF16);
        add("fin", m * dm * BF16);
        if self.n_gdp() > 0 {
            let g = d.gdp;
            add("gdp_u", m * (g.conv_channels() + g.o_dim()) as u64 * BF16);
            add("gdp_o", m * g.o_dim() as u64 * BF16);
            add("gdp_rec", m * g.record_bytes());
        }
        if self.kv_layers() > 0 {
            add("qkv", m * ((d.attn_heads + 2) * d.head_dim) as u64 * BF16);
            add("head_w", m * d.idx_heads as u64 * F32);
            add("x_ln", m * dm * BF16);
            add("q_idx", m * (d.idx_heads * d.idx_dim) as u64 * BF16);
            add("sel", m * d.idx_topk as u64 * 4);
            add("attn", m * (d.attn_heads * d.head_dim) as u64 * BF16);
            // Indexer scores of the CUDA top-k (K11): `max_context` positions for each row of a
            // group of SCORE_ROWS rows (the launcher takes the rows of a pass group by group).
            add("idx_scores", SCORE_ROWS as u64 * limits.max_context.max(1) as u64 * F32);
            // Partial sums of the CUDA attention (K12), which splits a row's selected positions
            // over blocks of 32 when there are few rows.
            add("attn_parts", smqa_parts_floats(all_rows.max(PART_ROWS), d.idx_topk.div_ceil(32), d.attn_heads, d.head_dim) * F32);
        }
        if self.has_ffn(FfnKind::Dense) {
            add("mlp_h", m * d.hidden as u64 * BF16);
        }
        if self.has_ffn(FfnKind::Moe) || self.mtp.is_some() {
            let k = d.top_k as u64;
            add("router_logits", m * d.experts as u64 * F32);
            add("route_ids", m * k * 4);
            add("route_w", m * k * 4);
            add("groups", GroupsLayout::new(d.experts, m as u32, d.top_k).bytes());
            add("lat_a", m * d.expert_latent as u64 * BF16);
            // Per (row, slot): the experts' hidden activations (FP16) and outputs (f32), K06–K08.
            add("moe_h", m * k * d.expert_hidden as u64 * 2);
            add("moe_y", m * k * d.expert_latent as u64 * F32);
            add("lat_out", m * d.expert_latent as u64 * BF16);
            add("lat_up", m * dm * BF16);
            add("shared_h", m * d.expert_hidden as u64 * BF16);
        }
        let step_rows = all_rows as u64;
        if self.has_ffn(FfnKind::Moe) {
            // Dual stream: the shared expert's output before `latent_up`'s joins it (K02, SUM).
            add("shared_y", step_rows * dm * F32);
        }
        add("logits", step_rows * d.vocab as u64 * F32);
        add("sampled", step_rows.max(8) * 4);
        if self.screen {
            add("cand_ids", step_rows * SCREEN_CAP as u64 * 4);
            add("cand_logits", step_rows * SCREEN_CAP as u64 * F32);
            // The screen's approximate logits: a device ranks them in memory (k13_screen.cu).
            add("approx", step_rows * d.vocab as u64 * F32);
        }
        if let Some(mtp) = self.mtp {
            // One row per entry each: the commit row's residual and block input, a draft pass's
            // output, and the two normed inputs of the drafter's FFN. Everything else the drafter
            // writes goes to trunk scratch that is free by then.
            let e = entries as u64;
            add("mtp_row", e * MTP_ROWS as u64 * dm * BF16);
            add("mtp_logits", e * mtp.shortlist as u64 * F32);
            if self.screen {
                // The draft head's own screen (lever L1, `enable_draft_screen`): a row of
                // approximate logits with the device's block maxima behind it, and its candidates.
                add("mtp_approx", e * (mtp.shortlist + DRAFT_SCREEN_BLOCKS) as u64 * F32);
                add("mtp_cand_ids", e * DRAFT_SCREEN_CAP as u64 * 4);
                add("mtp_cand_logits", e * DRAFT_SCREEN_CAP as u64 * F32);
            }
            if self.taps.is_some() {
                add("mtp_hcat", m * 3 * dm * BF16);
                add("mtp_fused", m * dm * BF16);
            }
        }
        ScratchPlan { buffers: b }
    }

    /// `moe_h` with the ring's slots, and never fewer than a step has routes.
    fn plan_for_ring(&self, plan: &mut ScratchPlan, limits: &Limits, ring: ExpertRing) {
        let d = &self.dims;
        if !self.w25 || (ring.n_mid, ring.k_lat) != (d.expert_hidden, d.expert_latent) {
            return;
        }
        let rows = ring.slots.div_ceil(d.top_k).max(most_step_rows(limits));
        for (_, bytes) in plan.buffers.iter_mut().filter(|b| b.0 == "moe_h") {
            *bytes = (*bytes).min(rows as u64 * d.top_k as u64 * d.expert_hidden as u64 * 2);
        }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
        }
        check_tensors(self, weights)?;
        if TapPlan::load(weights, self.spec.n_blocks, self.dims.d_model)? != self.taps {
            return Err(ArchError::BadShape("MtpTaps changed between opening and binding".into()));
        }
        let get = |role: TensorRole, layer: Option<u16>| -> Result<TensorView<'_>, ArchError> {
            weights.tensor(role, layer).map_err(|e| ArchError::MissingTensor(format!("{role:?} layer {layer:?}: {e}")))
        };
        let w = |role, layer| get(role, layer).map(|v| spk_weight(&v));
        let addr = |role, layer| get(role, layer).map(|v| v.device_addr);
        let host_f32 = |role, layer| -> Result<Vec<f32>, ArchError> {
            let v = get(role, layer)?;
            if v.host.is_empty() {
                return Err(ArchError::Unsupported(format!("{role:?} is not host-readable")));
            }
            Ok(bf16_slice_to_f32(v.host))
        };
        let gains = |role, layer| -> Result<Gains, ArchError> { Ok(Gains::from_logits(&host_f32(role, layer)?)) };
        let d = self.dims.d_model as usize;
        // The latent MoE of a trunk block or of the drafter's, reading its shortcut with `shortcut_norm`.
        let moe_w = |l: Option<u16>, shortcut_norm: Dev, shortcut_read: [f32; 3], prune: bool| -> Result<MoeW, ArchError> {
            let experts = w(TensorRole::MoeExperts, l)?;
            let w25 = experts.format == TensorFormat::W25Q2 as u32;
            Ok(MoeW {
                shortcut_norm,
                shortcut_read,
                gate: w(TensorRole::MoeGate, l)?,
                bias: addr(TensorRole::MoeRouterBias, l)?,
                latent_down: w(TensorRole::MoeLatentDown, l)?,
                latent_norm: addr(TensorRole::MoeLatentNorm, l)?,
                latent_up: w(TensorRole::MoeLatentUp, l)?,
                shared_w1: w(TensorRole::MoeSharedW1, l)?,
                shared_w2: w(TensorRole::MoeSharedW2, l)?,
                w25,
                sign_mask: if w25 { experts.aux } else { 0 },
                experts,
                prune,
                min_k: self.routing.min_k,
                cum_mass: self.routing.cum_mass,
            })
        };
        let mut blocks = vec![];
        for b in &self.blocks {
            let l = Some(b.index);
            let mixer = match b.mixer {
                MixerKind::Gdp { ordinal } => MixerW::Gdp {
                    ring_offset: ordinal as u64 * self.dims.gdp.state_bytes(),
                    wqkv: w(TensorRole::GdpWqkvGate, l)?,
                    decay_beta: addr(TensorRole::GdpDecayBeta, l)?,
                    conv: addr(TensorRole::GdpConv, l)?,
                    decay_params: addr(TensorRole::GdpDecayParams, l)?,
                    o_norm: addr(TensorRole::GdpOnorm, l)?,
                    o_proj: w(TensorRole::GdpOproj, l)?,
                },
                MixerKind::Dsa { kv_layer } => MixerW::Dsa {
                    kv_layer,
                    qkv: w(TensorRole::DsaQkv, l)?,
                    o_proj: w(TensorRole::DsaOproj, l)?,
                    wq_b: w(TensorRole::DsaIdxWq, l)?,
                    wk_wp: w(TensorRole::DsaIdxWkWp, l)?,
                    q_norm: addr(TensorRole::DsaIdxQnorm, l)?,
                    k_norm: addr(TensorRole::DsaIdxKnorm, l)?,
                },
            };
            let ffn = match b.ffn {
                FfnKind::None => FfnW::None,
                FfnKind::Dense => FfnW::Dense { w1: w(TensorRole::MlpW1, l)?, w2: w(TensorRole::MlpW2, l)? },
                FfnKind::Moe => {
                    let shortcut = host_f32(TensorRole::MoeShortcut, l)?;
                    if shortcut.len() != d + 3 {
                        return Err(ArchError::BadShape(format!("block {} shortcut has {} values", b.index, shortcut.len())));
                    }
                    FfnW::Moe(Box::new(moe_w(l, addr(TensorRole::MoeShortcut, l)?, read_gains(&shortcut[d..]), self.routing.prunes(b.index))?))
                }
            };
            let ffn_rn = if b.ffn == FfnKind::None { None } else { Some((addr(TensorRole::ResidFfnNorm, l)?, gains(TensorRole::ResidFfnLogits, l)?)) };
            blocks.push(BoundBlock {
                mixer_norm: addr(TensorRole::ResidMixerNorm, l)?,
                mixer_gains: gains(TensorRole::ResidMixerLogits, l)?,
                mixer,
                ffn_rn,
                ffn,
            });
        }
        let final_norm = host_f32(TensorRole::FinalNorm, None)?;
        if final_norm.len() != d + 3 {
            return Err(ArchError::BadShape(format!("final norm has {} values", final_norm.len())));
        }
        let mtp = match self.mtp {
            None => None,
            Some(plan) => {
                let l = Some(plan.layer);
                // `MTP_NORMS`: six RMSNorm weights of `d_model` values, in this order.
                let norms = addr(TensorRole::MtpNorms, l)?;
                let [norm_e, norm_h, attn_norm, ffn_norm, shortcut_norm, out_norm] = [0, 1, 2, 3, 4, 5].map(|i| norms + i * d as u64 * BF16);
                Some(Box::new(MtpW {
                    fusion: match self.taps {
                        Some(plan) => Some(Fusion { plan, fc: w(TensorRole::MtpFc3Tap, l)?, hcat: scratch.get("mtp_hcat")?, fused: scratch.get("mtp_fused")? }),
                        None => None,
                    },
                    kv_layer: plan.kv_layer,
                    norm_e,
                    norm_h,
                    attn_norm,
                    ffn_norm,
                    out_norm,
                    eagle: w(TensorRole::MtpEagle, l)?,
                    qkv: w(TensorRole::DsaQkv, l)?,
                    o_proj: w(TensorRole::DsaOproj, l)?,
                    wq_b: w(TensorRole::DsaIdxWq, l)?,
                    wk_wp: w(TensorRole::DsaIdxWkWp, l)?,
                    idx_norms: addr(TensorRole::MtpIdxNorms, l)?,
                    // The drafter's block reads plain rows, not the wide residual, and keeps every route.
                    moe: moe_w(l, shortcut_norm, [0.0; 3], false)?,
                    draft_head: w(TensorRole::MtpDraftHead, l)?,
                    shortlist: addr(TensorRole::MtpShortlistIds, l)?,
                    draft_q2: None,
                }))
            }
        };
        let q2 = if self.screen { Some((w(TensorRole::HeadQ2Codes, None)?, w(TensorRole::HeadQ2Params, None)?)) } else { None };
        let s = |name: &str| scratch.get(name);
        let opt = |name: &str| scratch.buffers.get(name).map(|b| b.dev).unwrap_or(0);
        let bufs = Bufs {
            streams: s("streams")?,
            xa: s("xa")?,
            xb: s("xb")?,
            upd: s("upd")?,
            fin: s("fin")?,
            gdp_u: opt("gdp_u"),
            gdp_o: opt("gdp_o"),
            gdp_rec: opt("gdp_rec"),
            idx_scores: opt("idx_scores"),
            score_stride: scratch.buffers.get("idx_scores").map(|b| (b.bytes / (SCORE_ROWS as u64 * F32)) as u32).unwrap_or(0),
            attn_parts: opt("attn_parts"),
            attn_parts_floats: scratch.buffers.get("attn_parts").map(|b| (b.bytes / F32) as u32).unwrap_or(0),
            qkv: opt("qkv"),
            head_w: opt("head_w"),
            x_ln: opt("x_ln"),
            q_idx: opt("q_idx"),
            sel: opt("sel"),
            attn: opt("attn"),
            mlp_h: opt("mlp_h"),
            router_logits: opt("router_logits"),
            route_ids: opt("route_ids"),
            route_w: opt("route_w"),
            groups: opt("groups"),
            lat_a: opt("lat_a"),
            moe_h: opt("moe_h"),
            moe_h_rows: scratch.buffers.get("moe_h").map_or(0, |b| (b.bytes / (self.dims.top_k as u64 * self.dims.expert_hidden as u64 * 2)) as u32),
            moe_y: opt("moe_y"),
            lat_out: opt("lat_out"),
            lat_up: opt("lat_up"),
            shared_h: opt("shared_h"),
            shared_y: opt("shared_y"),
            logits: s("logits")?,
            sampled: s("sampled")?,
            cand_ids: opt("cand_ids"),
            cand_logits: opt("cand_logits"),
            approx: opt("approx"),
            step_rows: scratch.buffers.get("logits").map(|b| (b.bytes / (self.dims.vocab as u64 * F32)) as u32).unwrap_or(1),
            mtp_entries: scratch.buffers.get("mtp_row").map_or(SPK_MAX_BATCH, |b| (b.bytes / (MTP_ROWS as u64 * self.dims.d_model as u64 * BF16)) as u32),
            mtp_row: opt("mtp_row"),
            mtp_logits: opt("mtp_logits"),
            mtp_approx: opt("mtp_approx"),
            mtp_cand_ids: opt("mtp_cand_ids"),
            mtp_cand_logits: opt("mtp_cand_logits"),
        };
        Ok(Box::new(BoundHybrid {
            dims: self.dims.clone(),
            ring_entries: self.window.ring_entries as u32,
            recurrent_bytes: self.state_geometry().recurrent_bytes,
            embed: w(TensorRole::EmbedTok, None)?,
            head: w(TensorRole::HeadInt4, None)?,
            final_norm: addr(TensorRole::FinalNorm, None)?,
            readout: read_gains(&final_norm[d..]),
            blocks,
            mtp,
            q2,
            screen: None,
            draft_screen: None,
            dual: false,
            bufs,
            control: scratch.control,
        }))
    }
}

/// The `SpkWeight` a kernel needs for a stored tensor.
pub fn spk_weight(v: &TensorView<'_>) -> SpkWeight {
    let d = v.desc;
    let dims = d.dims();
    let (n, k) = if d.format().is_some_and(|f| f.is_expert()) {
        (dims[1], dims[2])
    } else if dims.len() >= 2 {
        (dims[0], dims[1])
    } else {
        (dims[0], 1)
    };
    SpkWeight {
        dev: v.device_addr,
        bytes: d.bytes,
        format: d.format as u32,
        n,
        k,
        group: d.group,
        tile_rows: d.tile_rows,
        reserved: 0,
        stride_bytes: d.stride_bytes,
        sub_offsets: d.sub_offsets,
        aux: d.aux,
    }
}

/// The wide-residual gains of one sublayer, widened from its `[read, write, retention]` logits.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Gains {
    read: [f32; 3],
    write: [f32; 3],
    retain: [f32; 3],
}

/// What a sublayer adds to the streams: `upd`, or — after a dual-stream MoE block — the shared
/// expert's f32 output and `lat_up`, which K02 adds and rounds once.
#[derive(Debug, Clone, Copy)]
enum Update {
    Whole(Gains),
    Split(Gains),
}

impl Gains {
    fn from_logits(l: &[f32]) -> Gains {
        let f = |o: usize, g: &dyn Fn(f32) -> f32| [g(l[o]), g(l[o + 1]), g(l[o + 2])];
        Gains { read: f(0, &sigmoid), write: f(3, &|x| 2.0 * sigmoid(x)), retain: f(6, &|x| 1.0 - 0.1 * sigmoid(-x)) }
    }
}

fn read_gains(l: &[f32]) -> [f32; 3] {
    [sigmoid(l[0]), sigmoid(l[1]), sigmoid(l[2])]
}

enum MixerW {
    Gdp { ring_offset: u64, wqkv: SpkWeight, decay_beta: Dev, conv: Dev, decay_params: Dev, o_norm: Dev, o_proj: SpkWeight },
    Dsa { kv_layer: u32, qkv: SpkWeight, o_proj: SpkWeight, wq_b: SpkWeight, wk_wp: SpkWeight, q_norm: Dev, k_norm: Dev },
}

struct MoeW {
    shortcut_norm: Dev,
    shortcut_read: [f32; 3],
    gate: SpkWeight,
    bias: Dev,
    latent_down: SpkWeight,
    latent_norm: Dev,
    latent_up: SpkWeight,
    shared_w1: SpkWeight,
    shared_w2: SpkWeight,
    experts: SpkWeight,
    w25: bool,
    sign_mask: u64,
    prune: bool,
    min_k: u32,
    cum_mass: f32,
}

enum FfnW {
    None,
    Dense { w1: SpkWeight, w2: SpkWeight },
    Moe(Box<MoeW>),
}

struct BoundBlock {
    mixer_norm: Dev,
    mixer_gains: Gains,
    mixer: MixerW,
    ffn_rn: Option<(Dev, Gains)>,
    ffn: FfnW,
}

struct Fusion {
    plan: TapPlan,
    fc: SpkWeight,
    hcat: Dev,
    fused: Dev,
}

impl Fusion {
    /// The rows of `hcat` from row `first` of the trunk's pass on: three taps side by side.
    fn hcat_from(&self, first: u32) -> Dev {
        self.hcat + bf16_rows(first, self.fc.k)
    }

    /// Tap `slot` of `rows` rows of the trunk's pass from row `first` on, whose vectors are at `input`.
    fn capture(&self, sink: &mut dyn Backend, first: u32, rows: u32, slot: u32, input: Dev, eps: f32) -> Result<(), ArchError> {
        let d = self.fc.n;
        sink.launch(&KernelCall::ResidNorm(&SpkResidNormArgs {
            ops: SPK_RN_TAP,
            plain_in: input,
            out_a: self.hcat_from(first) + bf16_rows(slot, d),
            rows,
            d_model: d,
            eps,
            ..Default::default()
        }))?;
        Ok(())
    }
}

/// The drafter's weights. Its norms are plain RMSNorm weights (no wide residual, no gains).
struct MtpW {
    fusion: Option<Fusion>,
    kv_layer: u32,
    /// Of the paired token's embedding and of the hidden vector, before `eagle`.
    norm_e: Dev,
    norm_h: Dev,
    attn_norm: Dev,
    ffn_norm: Dev,
    /// Of the block's output, before the draft head.
    out_norm: Dev,
    /// `[d_model, 2·d_model]`: `[norm_e(embedding) ‖ norm_h(hidden)]` → the block's input.
    eagle: SpkWeight,
    qkv: SpkWeight,
    o_proj: SpkWeight,
    wq_b: SpkWeight,
    wk_wp: SpkWeight,
    /// `MTP_IDX_NORMS`, read by K11 with `SPK_DSA_PACKED_NORMS`.
    idx_norms: Dev,
    /// `shortcut_norm` is the block's `shortcut_moe_pre_norm`, applied to the block's input.
    moe: MoeW,
    draft_head: SpkWeight,
    shortlist: Dev,
    /// The draft head's Q2 copy `(codes, params)`, built by `enable_draft_screen`.
    draft_q2: Option<(SpkWeight, SpkWeight)>,
}

struct Bufs {
    streams: Dev,
    xa: Dev,
    xb: Dev,
    upd: Dev,
    fin: Dev,
    gdp_u: Dev,
    gdp_o: Dev,
    gdp_rec: Dev,
    idx_scores: Dev,
    /// Positions per row of `idx_scores`.
    score_stride: u32,
    attn_parts: Dev,
    /// Floats of `attn_parts`.
    attn_parts_floats: u32,
    qkv: Dev,
    head_w: Dev,
    x_ln: Dev,
    q_idx: Dev,
    sel: Dev,
    attn: Dev,
    mlp_h: Dev,
    router_logits: Dev,
    route_ids: Dev,
    route_w: Dev,
    groups: Dev,
    lat_a: Dev,
    moe_h: Dev,
    /// Rows `moe_h` has slots for; a longer prefill pass goes through K07's ring.
    moe_h_rows: u32,
    moe_y: Dev,
    lat_out: Dev,
    lat_up: Dev,
    shared_h: Dev,
    /// The shared expert's output of a dual-stream step in f32, before `lat_up` joins it.
    shared_y: Dev,
    logits: Dev,
    sampled: Dev,
    cand_ids: Dev,
    cand_logits: Dev,
    /// The screen's approximate logits, `[step_rows, vocab]` f32.
    approx: Dev,
    /// Rows `logits` and the candidate buffers hold: those of the largest step program.
    step_rows: u32,
    /// Entry capacity is independent of row capacity when windows have several rows.
    mtp_entries: u32,
    /// Five blocks of one row per entry: the commit row's residual after attention, its block
    /// input, a draft pass's output, and the two normed inputs of the drafter's FFN.
    mtp_row: Dev,
    mtp_logits: Dev,
    /// The draft screen's approximate logits (rows at the device's pitch) and candidates.
    mtp_approx: Dev,
    mtp_cand_ids: Dev,
    mtp_cand_logits: Dev,
}

/// The Q2 screen as the engine enabled it.
#[derive(Clone, Copy)]
struct Screen {
    margin: f32,
    cap: u32,
}

struct BoundHybrid {
    dims: HybridDims,
    ring_entries: u32,
    recurrent_bytes: u64,
    embed: SpkWeight,
    head: SpkWeight,
    final_norm: Dev,
    readout: [f32; 3],
    blocks: Vec<BoundBlock>,
    mtp: Option<Box<MtpW>>,
    /// The Q2 codes and parameters of the LM head, if the artifact has them.
    q2: Option<(SpkWeight, SpkWeight)>,
    screen: Option<Screen>,
    /// The draft head's screen (lever L1) as the engine enabled it.
    draft_screen: Option<Screen>,
    /// Dual stream (ADR-013 §3): a step's MoE blocks run their routed experts on the side lane.
    dual: bool,
    bufs: Bufs,
    control: ControlAddrs,
}

/// The epilogue of a K03/K04 launch.
#[derive(Clone, Copy)]
enum Epi {
    None,
    ClampedRelu2,
    Add(Dev),
    AddRounded(Dev),
    Wht64Half(u64),
    Half,
    F32,
}

/// How one pass is run: a prefill window, or the windows of a decode step's entries, one after
/// the other.
#[derive(Clone, Copy)]
enum Pass<'a> {
    Prefill(PrefillPass<'a>),
    Step { entries: u32, window: u32 },
}

impl Pass<'_> {
    fn rows(self) -> u32 {
        match self {
            Pass::Prefill(p) => p.rows(),
            Pass::Step { entries, window } => entries * window,
        }
    }
    fn entries(self) -> u32 {
        match self {
            Pass::Prefill(_) => 1,
            Pass::Step { entries, .. } => entries,
        }
    }
    /// `entry_rows` of the kernels that find a row's slot by its entry: 0 with one entry.
    fn entry_rows(self) -> u32 {
        match self {
            Pass::Step { entries, window } if entries > 1 => window,
            _ => 0,
        }
    }
    /// One row per entry of this step.
    fn single(self) -> Self {
        Pass::Step { entries: self.entries(), window: 1 }
    }
    /// The control blocks for kernels that may read them: prefill kernels run without one.
    fn ctl(self, c: &ControlAddrs) -> Dev {
        match self {
            Pass::Prefill(_) => 0,
            Pass::Step { .. } => c.ctl,
        }
    }
    /// Where K11 finds the position of row 0.
    fn at(self) -> KvAt {
        match self {
            Pass::Prefill(_) => KvAt::Prefill,
            Pass::Step { .. } => KvAt::FromCtl(0),
        }
    }
}

/// The position of row 0 of a K11 launch.
#[derive(Clone, Copy)]
enum KvAt {
    Prefill,
    /// `ctl->position` plus this offset.
    FromCtl(u64),
}

impl KvAt {
    /// `(start_position, from_ctl)`.
    fn args(self) -> (u64, u32) {
        match self {
            KvAt::Prefill => (0, 0), // Absolute positions come from the individual segments.
            KvAt::FromCtl(o) => (o, 1),
        }
    }
}

/// The inputs and the output of one latent MoE.
#[derive(Clone, Copy)]
struct MoeIo {
    /// The routed experts' input (the shortcut read).
    routed_x: Dev,
    /// The shared expert's input (the FFN read).
    shared_x: Dev,
    /// Added to the result: the drafter's residual. The trunk's write is K02's.
    resid: Option<Dev>,
    out: Dev,
    /// Where K05 counts the active routes; null leaves the count to the trunk's blocks.
    ctl: Dev,
}

/// Where K01 finds the id of each row: `u32` values `stride` bytes apart (0: consecutive), plus
/// `step` per row.
#[derive(Clone, Copy)]
struct Ids {
    at: Dev,
    stride: u32,
    step: u32,
}

impl Ids {
    fn consecutive(at: Dev) -> Ids {
        Ids { at, stride: 0, step: 0 }
    }
}

/// The DSA weights and scratch rows of one attention launch group.
#[derive(Clone, Copy)]
struct Attn {
    kv_layer: u32,
    wk_wp: SpkWeight,
    q_norm: Dev,
    k_norm: Dev,
    /// `SPK_DSA_PACKED_NORMS` or 0.
    norm_ops: u32,
}

const fn bf16_rows(rows: u32, width: u32) -> u64 {
    rows as u64 * width as u64 * BF16
}

impl BoundHybrid {
    fn linear(&self, sink: &mut dyn Backend, pass: Pass, w: SpkWeight, x: Dev, y: Dev, epi: Epi) -> Result<(), ArchError> {
        let (epilogue, add, mask) = match epi {
            Epi::None => (SPK_EPI_NONE, 0, 0),
            Epi::ClampedRelu2 => (SPK_EPI_CLAMPED_RELU2_BF16, 0, 0),
            Epi::AddRounded(add) => (SPK_EPI_ADD_ROUNDED_BF16, add, 0),
            Epi::Add(add) => (SPK_EPI_ADD_BF16, add, 0),
            Epi::Wht64Half(mask) => (SPK_EPI_WHT64_HALF, 0, mask),
            Epi::Half => (SPK_EPI_HALF, 0, 0),
            Epi::F32 => (SPK_EPI_F32, 0, 0),
        };
        let a = SpkLinearArgs {
            w,
            x,
            y,
            add,
            ctl: pass.ctl(&self.control),
            wht_sign_mask: mask,
            clamp: self.dims.clamp,
            epilogue,
            rows: pass.rows(),
            row_sel: SPK_ROWS_ALL,
            ksplit: 1,
            reserved: 0,
        };
        let call = match pass {
            Pass::Prefill(_) => KernelCall::LinearPrefill(&a),
            Pass::Step { .. } => KernelCall::LinearDecode(&a),
        };
        sink.launch(&call)?;
        Ok(())
    }

    /// K02 with an optional pending write, a read into `out_a`, and an optional second read.
    fn resid(
        &self,
        sink: &mut dyn Backend,
        rows: u32,
        write: Option<Update>,
        read_a: ([f32; 3], Dev, Dev),
        read_b: Option<([f32; 3], Dev, Dev)>,
    ) -> Result<(), ArchError> {
        let b = &self.bufs;
        let mut a = SpkResidNormArgs {
            streams: b.streams,
            update: b.upd,
            eps: self.dims.eps,
            rows,
            d_model: self.dims.d_model,
            ops: SPK_RN_READ_A,
            ..Default::default()
        };
        if let Some(u) = write {
            a.ops |= SPK_RN_WRITE;
            let g = match u {
                Update::Whole(g) => g,
                Update::Split(g) => {
                    a.ops |= SPK_RN_SUM;
                    (a.plain_in, a.update) = (b.shared_y, b.lat_up);
                    g
                }
            };
            a.write_gain = g.write;
            a.retain = g.retain;
        }
        (a.read_a, a.weight_a, a.out_a) = read_a;
        if let Some((g, w, out)) = read_b {
            a.ops |= SPK_RN_READ_B;
            (a.read_b, a.weight_b, a.out_b) = (g, w, out);
        }
        sink.launch(&KernelCall::ResidNorm(&a))?;
        Ok(())
    }

    /// K02 on plain rows: `out = rms_norm(x) · weight`.
    fn norm(&self, sink: &mut dyn Backend, rows: u32, x: Dev, weight: Dev, out: Dev) -> Result<(), ArchError> {
        let a = SpkResidNormArgs {
            plain_in: x,
            weight_a: weight,
            out_a: out,
            eps: self.dims.eps,
            ops: SPK_RN_PLAIN,
            rows,
            d_model: self.dims.d_model,
            ..Default::default()
        };
        sink.launch(&KernelCall::ResidNorm(&a))?;
        Ok(())
    }

    /// K02 on two sets of plain rows, each `(rows, norm weight)`: row r of `out` is
    /// `[rms_norm(a[r]) · weight_a ‖ rms_norm(b[r]) · weight_b]`, `2 · d_model` wide.
    fn norm_pair(&self, sink: &mut dyn Backend, rows: u32, a: (Dev, Dev), b: (Dev, Dev), out: Dev) -> Result<(), ArchError> {
        let args = SpkResidNormArgs {
            plain_in: a.0,
            weight_a: a.1,
            update: b.0,
            weight_b: b.1,
            out_a: out,
            eps: self.dims.eps,
            ops: SPK_RN_PLAIN | SPK_RN_PAIR,
            rows,
            d_model: self.dims.d_model,
            ..Default::default()
        };
        sink.launch(&KernelCall::ResidNorm(&args))?;
        Ok(())
    }

    /// K01 into plain rows: the embeddings of `rows` ids.
    fn embed_plain(&self, sink: &mut dyn Backend, ids: Ids, table: SpkWeight, out: Dev, rows: u32) -> Result<(), ArchError> {
        let a = SpkEmbedGatherArgs {
            ctl: self.control.ctl,
            ids: ids.at,
            table,
            streams: 0,
            plain: out,
            rows,
            d_model: self.dims.d_model,
            ids_stride: ids.stride,
            id_step: ids.step,
            ..Default::default()
        };
        sink.launch(&KernelCall::EmbedGather(&a))?;
        Ok(())
    }

    /// The trunk over `pass.rows()` rows, ending with the final readout in `fin`.
    fn trunk(&self, pass: Pass, track_mtp: bool, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let rows = pass.rows();
        let embed = SpkEmbedGatherArgs {
            ctl: c.ctl,
            ids: if matches!(pass, Pass::Prefill(_)) { c.ids } else { 0 },
            table: self.embed,
            streams: b.streams,
            plain: 0,
            rows,
            d_model: dm.d_model,
            entry_rows: pass.entry_rows(),
            ..Default::default()
        };
        sink.launch(&KernelCall::EmbedGather(&embed))?;
        let mut pending: Option<Update> = None;
        let fusion = self.mtp.as_ref().filter(|_| track_mtp).and_then(|m| m.fusion.as_ref());
        for (index, blk) in self.blocks.iter().enumerate() {
            let shortcut = match &blk.ffn {
                FfnW::Moe(m) => Some((m.shortcut_read, m.shortcut_norm, b.xb)),
                _ => None,
            };
            self.resid(sink, rows, pending.take(), (blk.mixer_gains.read, blk.mixer_norm, b.xa), shortcut)?;
            // Capture before the mixer or FFN can reuse xa, and before any fork.
            if let Some(f) = fusion {
                if let Some(slot) = f.plan.mixer_blocks.iter().position(|&i| i == index) {
                    f.capture(sink, 0, rows, slot as u32, b.xa, dm.eps)?;
                }
            }
            if let (true, Pass::Step { .. }, FfnW::Moe(m), Some((norm, g))) = (self.dual, pass, &blk.ffn, blk.ffn_rn) {
                // The routed experts read the shortcut (`xb`) alone, which the read above wrote:
                // they run on the side lane beside the mixer, the FFN read and the whole shared
                // expert, and touch none of their buffers (`moe_routed`). Neither lane waits for
                // the other's output: the next K02 adds the two (`Update::Split`), after the join.
                sink.fork()?;
                sink.lane(true)?;
                self.moe_routed(m, pass, MoeIo { routed_x: b.xb, shared_x: b.xa, resid: None, out: b.upd, ctl: pass.ctl(c) }, sink)?;
                sink.lane(false)?;
                self.mixer(blk, pass, sink)?;
                self.resid(sink, rows, Some(Update::Whole(blk.mixer_gains)), (g.read, norm, b.xa), None)?;
                self.linear(sink, pass, m.shared_w1, b.xa, b.shared_h, Epi::ClampedRelu2)?;
                self.linear(sink, pass, m.shared_w2, b.shared_h, b.shared_y, Epi::F32)?;
                sink.join()?;
                pending = Some(Update::Split(g));
                continue;
            }
            self.mixer(blk, pass, sink)?;
            pending = Some(Update::Whole(blk.mixer_gains));
            let Some((norm, g)) = blk.ffn_rn else { continue };
            self.resid(sink, rows, pending.take(), (g.read, norm, b.xa), None)?;
            match &blk.ffn {
                FfnW::None => unreachable!("an FFN read without an FFN"),
                FfnW::Dense { w1, w2 } => {
                    self.linear(sink, pass, *w1, b.xa, b.mlp_h, Epi::ClampedRelu2)?;
                    self.linear(sink, pass, *w2, b.mlp_h, b.upd, Epi::None)?;
                }
                FfnW::Moe(m) => self.moe(m, pass, MoeIo { routed_x: b.xb, shared_x: b.xa, resid: None, out: b.upd, ctl: pass.ctl(c) }, sink)?,
            }
            pending = Some(Update::Whole(g));
        }
        self.resid(sink, rows, pending, (self.readout, self.final_norm, b.fin), None)
    }

    fn mixer(&self, blk: &BoundBlock, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let rows = pass.rows();
        match &blk.mixer {
            MixerW::Gdp { ring_offset, wqkv, decay_beta, conv, decay_params, o_norm, o_proj } => {
                self.linear(sink, pass, *wqkv, b.xa, b.gdp_u, Epi::None)?;
                let g = dm.gdp;
                match pass {
                    Pass::Prefill(prefill) => {
                        for segment in prefill.segments() {
                            let (p, first) = (segment.prompt, segment.first);
                            let a = SpkGdpPrefillArgs {
                                u: b.gdp_u + bf16_rows(first, g.conv_channels() + g.o_dim()),
                                x: b.xa + bf16_rows(first, dm.d_model),
                                out: b.gdp_o + bf16_rows(first, g.o_dim()),
                                records: b.gdp_rec,
                                decay_beta: *decay_beta,
                                conv: *conv,
                                decay_params: *decay_params,
                                o_norm_weight: *o_norm,
                                slot: segment.slot(c),
                                ring_offset: *ring_offset,
                                ring_in: p.ring_in,
                                ring_out: p.ring_out,
                                checkpoint_bitmap: c.checkpoint_bitmap + 16 * segment.entry as u64,
                                checkpoint_out: c.checkpoint_out + segment.record as u64 * self.recurrent_bytes,
                                start_position: p.start,
                                rows: p.len,
                                heads: g.heads,
                                key_dim: g.key_dim,
                                value_dim: g.value_dim,
                                householder: g.householder,
                                d_model: dm.d_model,
                            };
                            sink.launch(&KernelCall::GdpPrefill(&a))?;
                        }
                    }
                    Pass::Step { .. } => {
                        let a = SpkGdpDecodeArgs {
                            u: b.gdp_u,
                            x: b.xa,
                            out: b.gdp_o,
                            decay_beta: *decay_beta,
                            conv: *conv,
                            decay_params: *decay_params,
                            o_norm_weight: *o_norm,
                            ctl: c.ctl,
                            slot: c.slot,
                            ring_offset: *ring_offset,
                            rows,
                            heads: g.heads,
                            key_dim: g.key_dim,
                            value_dim: g.value_dim,
                            householder: g.householder,
                            flags: SPK_GDP_FACTOR_COMMIT,
                            d_model: dm.d_model,
                            records: b.gdp_rec,
                            entry_rows: pass.entry_rows(),
                            ..Default::default()
                        };
                        sink.launch(&KernelCall::GdpDecode(&a))?;
                    }
                }
                self.linear(sink, pass, *o_proj, b.gdp_o, b.upd, Epi::None)
            }
            MixerW::Dsa { kv_layer, qkv, o_proj, wq_b, wk_wp, q_norm, k_norm } => {
                let attn = Attn { kv_layer: *kv_layer, wk_wp: *wk_wp, q_norm: *q_norm, k_norm: *k_norm, norm_ops: 0 };
                self.linear(sink, pass, *qkv, b.xa, b.qkv, Epi::None)?;
                self.dsa_index(sink, pass, pass.at(), &attn, SPK_DSA_APPEND)?;
                self.linear(sink, pass, *wq_b, b.x_ln, b.q_idx, Epi::None)?;
                self.dsa_index(sink, pass, pass.at(), &attn, SPK_DSA_TOPK)?;
                self.attend(sink, pass, *kv_layer)?;
                self.linear(sink, pass, *o_proj, b.attn, b.upd, Epi::None)
            }
        }
    }

    /// K11 over `pass.rows()` rows. `ops` is the append (KV rows and indexer keys from `qkv` and
    /// `xa`, leaving `head_w` and `x_ln`) or the top-k (from `q_idx` and `head_w` into `sel`).
    fn dsa_index(&self, sink: &mut dyn Backend, pass: Pass, at: KvAt, w: &Attn, ops: u32) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let (start_position, from_ctl) = at.args();
        let append = ops & SPK_DSA_APPEND != 0;
        let idx = SpkDsaIndexArgs {
            qkv: b.qkv,
            x: b.xa,
            q_idx: b.q_idx,
            wk_wp: w.wk_wp,
            q_norm: w.q_norm,
            k_norm: w.k_norm,
            head_w: b.head_w,
            x_ln: b.x_ln,
            sel: b.sel,
            ctl: pass.ctl(c),
            slot: c.slot,
            start_position,
            ops: if append { ops | w.norm_ops } else { ops },
            rows: pass.rows(),
            kv_layer: w.kv_layer,
            topk: dm.idx_topk,
            from_ctl,
            row_sel: SPK_ROWS_ALL,
            q_heads: dm.attn_heads,
            head_dim: dm.head_dim,
            idx_heads: dm.idx_heads,
            idx_dim: dm.idx_dim,
            scores: b.idx_scores,
            scores_stride: b.score_stride,
            scores_rows: SCORE_ROWS,
            entry_rows: pass.entry_rows(),
            reserved: 0,
        };
        if let Pass::Prefill(prefill) = pass {
            // Slot-local absolute positions bound both the append and the causal top-k.
            // Score tiles are temporary and can be reused by the next launch.
            for segment in prefill.segments() {
                let r = segment.first;
                let local = SpkDsaIndexArgs {
                    slot: segment.slot(c),
                    start_position: segment.prompt.start,
                    rows: segment.prompt.len,
                    qkv: b.qkv + bf16_rows(r, (dm.attn_heads + 2) * dm.head_dim),
                    x: b.xa + bf16_rows(r, dm.d_model),
                    q_idx: b.q_idx + bf16_rows(r, dm.idx_heads * dm.idx_dim),
                    head_w: b.head_w + r as u64 * dm.idx_heads as u64 * F32,
                    x_ln: b.x_ln + bf16_rows(r, dm.d_model),
                    sel: b.sel + r as u64 * dm.idx_topk as u64 * 4,
                    ..idx
                };
                sink.launch(&KernelCall::DsaIndex(&local))?;
            }
        } else {
            sink.launch(&KernelCall::DsaIndex(&idx))?;
        }
        Ok(())
    }

    /// K12 over `pass.rows()` rows: the queries from `qkv`, the selection from `sel`, the result
    /// into `attn`.
    fn attend(&self, sink: &mut dyn Backend, pass: Pass, kv_layer: u32) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let att = SpkSmqaArgs {
            qkv: b.qkv,
            sel: b.sel,
            out: b.attn,
            ctl: pass.ctl(c),
            slot: c.slot,
            rows: pass.rows(),
            kv_layer,
            heads: dm.attn_heads,
            head_dim: dm.head_dim,
            topk: dm.idx_topk,
            row_sel: SPK_ROWS_ALL,
            parts: b.attn_parts,
            parts_floats: b.attn_parts_floats,
            entry_rows: pass.entry_rows(),
        };
        if let Pass::Prefill(prefill) = pass {
            for segment in prefill.segments() {
                let r = segment.first;
                let local = SpkSmqaArgs {
                    slot: segment.slot(c),
                    rows: segment.prompt.len,
                    qkv: b.qkv + bf16_rows(r, (dm.attn_heads + 2) * dm.head_dim),
                    sel: b.sel + r as u64 * dm.idx_topk as u64 * 4,
                    out: b.attn + bf16_rows(r, dm.attn_heads * dm.head_dim),
                    ..att
                };
                sink.launch(&KernelCall::SmqaAttend(&local))?;
            }
        } else {
            sink.launch(&KernelCall::SmqaAttend(&att))?;
        }
        Ok(())
    }

    /// Routed experts on `io.routed_x`, the shared expert on `io.shared_x`; their sum, plus
    /// `io.resid` if any, goes to `io.out`.
    fn moe(&self, m: &MoeW, pass: Pass, io: MoeIo, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        self.moe_routed(m, pass, io, sink)?;
        self.linear(sink, pass, m.shared_w1, io.shared_x, b.shared_h, Epi::ClampedRelu2)?;
        self.linear(sink, pass, m.shared_w2, b.shared_h, io.out, Epi::Add(b.lat_up))
    }

    /// The routed half of a MoE block: [`Self::moe_experts`], then `latent_up` into `lat_up`
    /// (plus `io.resid` if any). It reads `io.routed_x` (and `io.resid`) and the control block's
    /// route count (an atomic add, K05) and writes only the router's and the experts' own
    /// buffers: what the dual-stream order runs beside the mixer.
    fn moe_routed(&self, m: &MoeW, pass: Pass, io: MoeIo, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.moe_experts(m, pass, io, sink)?;
        self.linear(sink, pass, m.latent_up, self.bufs.lat_out, self.bufs.lat_up, io.resid.map_or(Epi::None, Epi::Add))
    }

    /// K05 on `io.routed_x`, `latent_down`, and K06–K08 with the reduction and the latent norm,
    /// into `lat_out`.
    fn moe_experts(&self, m: &MoeW, pass: Pass, io: MoeIo, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, dm) = (&self.bufs, &self.dims);
        let rows = pass.rows();
        let router = SpkRouterArgs {
            gate: m.gate,
            bias: m.bias,
            x: io.routed_x,
            logits_in: 0,
            logits: b.router_logits,
            ids: b.route_ids,
            weights: b.route_w,
            groups: b.groups,
            ctl: io.ctl,
            routed_scale: dm.routed_scale,
            cum_mass: m.cum_mass,
            top_k: dm.top_k,
            min_k: m.min_k,
            prune: m.prune as u32,
            rows,
            row_sel: SPK_ROWS_ALL,
            group_width: 16,
            entry_rows: pass.entry_rows(),
            reserved: 0,
        };
        sink.launch(&KernelCall::RouterTopk(&router))?;
        // W25 experts take the latent rotated (WHT64 with the file's sign mask); MXFP4 plain FP16.
        let epi = if m.w25 { Epi::Wht64Half(m.sign_mask) } else { Epi::Half };
        self.linear(sink, pass, m.latent_down, io.routed_x, b.lat_a, epi)?;
        let e = SpkExpertArgs {
            experts: m.experts,
            a: b.lat_a,
            groups: b.groups,
            h: b.moe_h,
            y: b.moe_y,
            out: b.lat_out,
            latent_norm_weight: m.latent_norm,
            eps: dm.eps,
            clamp: dm.clamp,
            rows,
            chunk_rows: rows.min(b.moe_h_rows),
            flags: 0,
            top_k: dm.top_k,
        };
        let call = match (m.w25, pass) {
            (false, _) => KernelCall::Mxfp4Moe(&e),
            (true, Pass::Prefill(_)) => KernelCall::W25Prefill(&e),
            (true, Pass::Step { .. }) => KernelCall::W25Decode(&e),
        };
        sink.launch(&call)?;
        Ok(())
    }

    /// K13 over the rows of `pass`, from the trunk's readout: the full INT4 head into `logits`, the
    /// Q2 screen and its exact rescore into the candidate buffers, or both (`Audit`).
    fn head(&self, sink: &mut dyn Backend, mode: HeadMode, pass: Pass) -> Result<(), ArchError> {
        let b = &self.bufs;
        let mut a = SpkHeadArgs {
            head: self.head,
            x: b.fin,
            ctl: pass.ctl(&self.control),
            rows: pass.rows(),
            row_sel: SPK_ROWS_ALL,
            entry_rows: pass.entry_rows(),
            ..Default::default()
        };
        if mode != HeadMode::Screen {
            a.ops |= SPK_HEAD_FULL;
            a.logits = b.logits;
        }
        if mode != HeadMode::Full {
            let (Some(s), Some((codes, params))) = (self.screen, self.q2) else {
                return Err(ArchError::Unsupported("the Q2 screen is not enabled".into()));
            };
            a.ops |= SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
            (a.q2_codes, a.q2_params, a.cand_ids, a.cand_logits, a.approx) = (codes, params, b.cand_ids, b.cand_logits, b.approx);
            (a.margin, a.cap, a.min_rank) = (s.margin, s.cap, SCREEN_MIN_RANK);
        }
        sink.launch(&KernelCall::HeadScreen(&a))?;
        Ok(())
    }

    /// K14 over the rows of `pass`: sampling (from the candidates of a screened head, or the
    /// logits) into `sampled`, verification of `sampled` against each window's drafts, or both.
    fn sample_verify(&self, sink: &mut dyn Backend, ops: u32, pass: Pass, candidates: bool) -> Result<(), ArchError> {
        let b = &self.bufs;
        let cap = self.screen.filter(|_| candidates).map_or(0, |s| s.cap);
        let a = SpkSampleArgs {
            ctl: self.control.ctl,
            cand_ids: if candidates { b.cand_ids } else { 0 },
            cand_logits: if candidates { b.cand_logits } else { 0 },
            logits: b.logits,
            sampled: b.sampled,
            ops,
            rows: pass.rows(),
            cap,
            vocab: self.dims.vocab,
            ring_entries: self.ring_entries,
            entry_rows: pass.entry_rows(),
        };
        sink.launch(&KernelCall::SampleVerify(&a))?;
        Ok(())
    }

    fn drafter(&self, d: Drafter) -> Result<Option<(&MtpW, u8)>, ArchError> {
        match (d, &self.mtp) {
            (Drafter::Off, _) => Ok(None),
            (_, None) => Err(ArchError::Unsupported("the artifact has no MTP drafter".into())),
            (Drafter::Draft(n), Some(_)) if n as u32 + 2 > self.ring_entries => {
                Err(ArchError::Unsupported(format!("{n} drafts (at most {})", self.ring_entries - 2)))
            }
            (d, Some(m)) => Ok(Some((m, d.drafts()))),
        }
    }

    /// The drafter's rows for `pass`: the embeddings of the `pass.rows()` ids at `ids` (the token
    /// after each row) paired with the trunk readouts (optionally fused), through `eagle` into the block's
    /// input (`upd`), then the block's KV rows and indexer keys at `at`. Leaves `qkv`, `head_w`
    /// and `x_ln` for [`Self::mtp_attend`]. `first` is the row of the trunk's pass that `pass` begins
    /// at: a run of a packed prefill reads its own readouts and taps there, and writes from row 0.
    fn mtp_append(&self, m: &MtpW, pass: Pass, first: u32, at: KvAt, ids: Ids, sink: &mut dyn Backend) -> Result<(), ArchError> {
        // Only trunk rows reach this point. Chained drafts call mtp_input directly.
        // fin and the first two slots survive sampling, including split step graphs.
        let fin = self.bufs.fin + bf16_rows(first, self.dims.d_model);
        let hidden = if let Some(f) = &m.fusion {
            f.capture(sink, first, pass.rows(), 2, fin, self.dims.eps)?;
            self.linear(sink, pass, f.fc, f.hcat_from(first), f.fused, Epi::AddRounded(fin))?;
            f.fused
        } else {
            fin
        };
        self.mtp_input(m, pass, ids, hidden, sink)?;
        self.mtp_kv(m, pass, at, sink)
    }

    /// The drafter's block input (`upd`) for `pass.rows()` rows: the embeddings of the ids at
    /// `ids` paired with the hidden vectors at `hidden`, through `eagle`.
    fn mtp_input(&self, m: &MtpW, pass: Pass, ids: Ids, hidden: Dev, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, dm) = (&self.bufs, &self.dims);
        let rows = pass.rows();
        // The trunk is done with its wide residual: its three rows per row hold the embeddings and
        // the pair.
        let (emb, pair) = (b.streams, b.streams + bf16_rows(rows, dm.d_model));
        self.embed_plain(sink, ids, self.embed, emb, rows)?;
        self.norm_pair(sink, rows, (emb, m.norm_e), (hidden, m.norm_h), pair)?;
        self.linear(sink, pass, m.eagle, pair, b.upd, Epi::None)
    }

    /// The block's KV rows and indexer keys at `at`, from its input in `upd`.
    fn mtp_kv(&self, m: &MtpW, pass: Pass, at: KvAt, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        self.norm(sink, pass.rows(), b.upd, m.attn_norm, b.xa)?;
        self.linear(sink, pass, m.qkv, b.xa, b.qkv, Epi::None)?;
        self.dsa_index(sink, pass, at, &self.mtp_attn(m), SPK_DSA_APPEND)
    }

    fn mtp_attn(&self, m: &MtpW) -> Attn {
        Attn {
            kv_layer: m.kv_layer,
            wk_wp: m.wk_wp,
            q_norm: m.idx_norms,
            k_norm: m.idx_norms + bf16_rows(1, self.dims.d_model),
            norm_ops: SPK_DSA_PACKED_NORMS,
        }
    }

    /// The drafter's attention for the rows [`Self::mtp_append`] left, row 0 of them at `at`: the
    /// residual after attention (`o_proj · attention + block input`) goes to `xb`.
    fn mtp_attend(&self, m: &MtpW, pass: Pass, at: KvAt, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        self.linear(sink, pass, m.wq_b, b.x_ln, b.q_idx, Epi::None)?;
        self.dsa_index(sink, pass, at, &self.mtp_attn(m), SPK_DSA_TOPK)?;
        self.attend(sink, pass, m.kv_layer)?;
        self.linear(sink, pass, m.o_proj, b.attn, b.xb, Epi::Add(b.upd))
    }

    /// Block `i` of `mtp_row`: a row per entry of `one`.
    fn mtp_rows(&self, one: Pass, i: u32) -> Dev {
        self.bufs.mtp_row + bf16_rows(i * one.entries(), self.dims.d_model)
    }

    /// The drafter's latent MoE for one row per entry, from the residual after attention `r1` and
    /// the block's input `h`, into the block's output: the shared expert on the normed residual,
    /// the routed experts on the normed input, `r1` added. `beside` is what computes `r1` (the
    /// attention of a pass j ≥ 1; nothing at j = 0), launched first.
    ///
    /// With dual stream (ADR-013 §3) the routed experts need only `h`: they run on the side lane
    /// from their input norm to the experts' output, beside `beside`, the FFN read and the shared
    /// expert's first matrix. `latent_up`, which adds `r1`, and the second matrix follow the
    /// join. Every launch computes what it computes in one stream, so the draft is the same.
    fn mtp_ffn(
        &self,
        m: &MtpW,
        one: Pass,
        r1: Dev,
        h: Dev,
        beside: &dyn Fn(&mut dyn Backend) -> Result<(), ArchError>,
        sink: &mut dyn Backend,
    ) -> Result<(), ArchError> {
        let (b, rows) = (&self.bufs, one.rows());
        let (out, shared_x, routed_x) = (self.mtp_rows(one, 2), self.mtp_rows(one, 3), self.mtp_rows(one, 4));
        let io = MoeIo { routed_x, shared_x, resid: Some(r1), out, ctl: 0 };
        if !self.dual {
            beside(sink)?;
            if rows == 1 {
                // One launch for both reads of the FFN: the normed residual (the shared expert's
                // input) and, beside it, the normed block input (the shortcut: router and routed
                // experts). Each half is the single norm's, bit for bit.
                self.norm_pair(sink, 1, (r1, m.ffn_norm), (h, m.moe.shortcut_norm), shared_x)?;
            } else {
                self.norm(sink, rows, r1, m.ffn_norm, shared_x)?;
                self.norm(sink, rows, h, m.moe.shortcut_norm, routed_x)?;
            }
            return self.moe(&m.moe, one, io, sink);
        }
        sink.fork()?;
        sink.lane(true)?;
        self.norm(sink, rows, h, m.moe.shortcut_norm, routed_x)?;
        self.moe_experts(&m.moe, one, io, sink)?;
        sink.lane(false)?;
        beside(sink)?;
        self.norm(sink, rows, r1, m.ffn_norm, shared_x)?;
        self.linear(sink, one, m.moe.shared_w1, shared_x, b.shared_h, Epi::ClampedRelu2)?;
        sink.join()?;
        self.linear(sink, one, m.moe.latent_up, b.lat_out, b.lat_up, Epi::Add(r1))?;
        self.linear(sink, one, m.moe.shared_w2, b.shared_h, out, Epi::Add(b.lat_up))
    }

    /// The drafter block's output norm into `xa` (what the draft head reads and the next pass
    /// pairs), and the draft head's choice for each entry into its `ctl->window_ids[1 + j]`.
    fn mtp_head(&self, m: &MtpW, one: Pass, j: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c) = (&self.bufs, &self.control);
        self.norm(sink, one.rows(), self.mtp_rows(one, 2), m.out_norm, b.xa)?;
        // No fault reporting via ctl: what the drafter computes is never a fault of the step, and a draft
        // that is not a number's argmax is just a draft that verification rejects.
        let mut a = SpkHeadArgs {
            head: m.draft_head,
            shortlist: m.shortlist,
            x: b.xa,
            logits: b.mtp_logits,
            argmax_out: c.ctl + SpkStepCtl::window_id_offset(1 + j as usize),
            argmax_stride: SpkStepCtl::BYTES as u32,
            ctl: 0,
            ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX,
            rows: one.rows(),
            row_sel: SPK_ROWS_ALL,
            entry_rows: one.entry_rows(),
            ..Default::default()
        };
        if let (Some(s), Some((codes, params))) = (self.draft_screen, m.draft_q2) {
            // Lever L1: the argmax of the exact logits of the rows the Q2 copy keeps.
            (a.ops, a.reserved, a.logits) = (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX, SPK_M2_HEAD_DRAFT, 0);
            (a.q2_codes, a.q2_params, a.approx, a.cand_ids, a.cand_logits) = (codes, params, b.mtp_approx, b.mtp_cand_ids, b.mtp_cand_logits);
            (a.margin, a.cap) = (s.margin, s.cap);
            a.draft_index = 1 + u32::from(j);
        }
        sink.launch(&KernelCall::HeadScreen(&a))?;
        Ok(())
    }

    /// Drafts `1 … n − 1`, after K14 advanced the control block: pass `j` pairs the previous
    /// pass's normed output (`xa`) with the embedding of draft `j − 1` (`window_ids[j]`) at position
    /// `ctl->position + j − 1`. The KV rows it writes are beyond the context: the next window's
    /// pass writes them again from what was sampled.
    fn mtp_more_drafts(&self, m: &MtpW, one: Pass, n: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        for j in 1..n {
            let at = KvAt::FromCtl(j as u64 - 1);
            self.mtp_input(m, one, self.ctl_field(SpkStepCtl::window_id_offset(j as usize)), b.xa, sink)?;
            let attention = |sink: &mut dyn Backend| -> Result<(), ArchError> {
                self.mtp_kv(m, one, at, sink)?;
                self.mtp_attend(m, one, at, sink)
            };
            self.mtp_ffn(m, one, b.xb, b.upd, &attention, sink)?;
            self.mtp_head(m, one, j, sink)?;
        }
        Ok(())
    }

    /// One 32-bit field of every entry's control block, as K01 reads ids.
    fn ctl_field(&self, offset: u64) -> Ids {
        Ids { at: self.control.ctl + offset, stride: SpkStepCtl::BYTES as u32, step: 0 }
    }

    /// K01 as a gather: for each entry of `pass`, row `commit_row` of its window among the rows at
    /// `table`, into `out`.
    fn commit_rows(&self, sink: &mut dyn Backend, table: Dev, pass: Pass, out: Dev) -> Result<(), ArchError> {
        let (d, rows, entries) = (self.dims.d_model, pass.rows(), pass.entries());
        let t = SpkWeight { dev: table, bytes: bf16_rows(rows, d), format: TensorFormat::RawBf16 as u32, n: rows, k: d, ..Default::default() };
        let ids = Ids { step: rows / entries, ..self.ctl_field(SpkStepCtl::COMMIT_ROW_OFFSET) };
        self.embed_plain(sink, ids, t, out, entries)
    }

    /// Everything of a step after its sampling: the drafter's rows for the windows, K14's
    /// verification, and the drafts for the next step.
    fn after_sampling(&self, pass: Pass, drafter: Drafter, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        let Some((m, drafts)) = self.drafter(drafter)? else {
            return self.sample_verify(sink, SPK_SV_VERIFY, pass, false);
        };
        // Before verification moves the control blocks: row r of a window is at `position + r`, and
        // pairs the trunk's readout of its row with the token sampled from it.
        self.mtp_append(m, pass, 0, KvAt::FromCtl(0), Ids::consecutive(b.sampled), sink)?;
        if drafts > 0 {
            self.mtp_attend(m, pass, KvAt::FromCtl(0), sink)?;
        }
        self.sample_verify(sink, SPK_SV_VERIFY, pass, false)?;
        if drafts > 0 {
            let one = pass.single();
            let (r1, h) = (self.mtp_rows(one, 0), self.mtp_rows(one, 1));
            self.commit_rows(sink, b.xb, pass, r1)?;
            self.commit_rows(sink, b.upd, pass, h)?;
            // Draft 0 of each entry, from its commit row.
            self.mtp_ffn(m, one, r1, h, &|_| Ok(()), sink)?;
            self.mtp_head(m, one, 0, sink)?;
            self.mtp_more_drafts(m, one, drafts, sink)?;
        }
        Ok(())
    }
}

impl BoundArch for BoundHybrid {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.emit_prefill_pass(PrefillPass::new(&[rows])?, sink)
    }

    fn packs_prefill(&self) -> bool {
        true
    }

    fn emit_prefill_pass(&self, prefill: PrefillPass<'_>, sink: &mut dyn Backend) -> Result<(), ArchError> {
        // One prompt that feeds the drafter is enough for the trunk to capture the taps, of all rows at once.
        let track_mtp = prefill.prompts().iter().any(|p| p.mtp);
        self.trunk(Pass::Prefill(prefill), track_mtp, sink)?;
        // Row r pairs with the token after it in its own prompt.
        let successors = self.control.ids + if prefill.prompts().len() == 1 { 4 } else { prefill.rows() as u64 * 4 };
        for (first, run) in prefill.mtp_runs() {
            let Some(m) = &self.mtp else { return Err(ArchError::Unsupported("the artifact has no MTP drafter".into())) };
            let ids = Ids::consecutive(successors + first as u64 * 4);
            self.mtp_append(m, Pass::Prefill(run), first, KvAt::Prefill, ids, sink)?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (entries, window) = (shape.entries as u32, 1 + shape.k as u32);
        if window + 1 > self.ring_entries {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, self.ring_entries - 2)));
        }
        if entries == 0 || entries > SPK_MAX_BATCH.min(self.bufs.mtp_entries) {
            return Err(ArchError::Unsupported(format!("{entries} entries exceed the step capacity")));
        }
        if entries * window > self.bufs.step_rows {
            return Err(ArchError::Unsupported(format!("{entries} entries of {window} rows (scratch holds {} rows)", self.bufs.step_rows)));
        }
        let pass = Pass::Step { entries, window };
        if matches!(shape.part, StepPart::Whole | StepPart::TargetOnly) {
            self.trunk(pass, shape.drafter != Drafter::Off, sink)?;
        }
        if shape.part != StepPart::DraftOnly {
            self.head(sink, shape.head, pass)?;
        }
        match shape.part {
            StepPart::TargetOnly | StepPart::HeadOnly => Ok(()),
            StepPart::DraftOnly => self.after_sampling(pass, shape.drafter, sink),
            StepPart::Whole => {
                let candidates = shape.head != HeadMode::Full;
                if shape.drafter == Drafter::Off {
                    return self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, pass, candidates);
                }
                self.sample_verify(sink, SPK_SV_SAMPLE, pass, candidates)?;
                self.after_sampling(pass, shape.drafter, sink)
            }
        }
    }

    fn outputs(&self) -> ProgramOutputs {
        ProgramOutputs { logits: self.bufs.logits, sampled: self.bufs.sampled }
    }

    fn enable_screen(&mut self, margin: f32, cap: u32) -> bool {
        let fits = self.q2.is_some() && self.bufs.cand_ids != 0 && (1..=SCREEN_CAP).contains(&cap) && margin.is_finite() && margin >= 0.0;
        if fits {
            self.screen = Some(Screen { margin, cap });
        }
        fits
    }

    fn enable_dual_stream(&mut self) -> bool {
        self.dual = self.blocks.iter().any(|blk| matches!(blk.ffn, FfnW::Moe(_)) && blk.ffn_rn.is_some());
        self.dual
    }

    /// The trunk's experts, if the recipe has them in MXFP4, and the drafter's, one tensor after the
    /// other through one image. A tensor the backend does not find usable stays as it is.
    fn pack_scales(&mut self, backend: &mut dyn Backend) -> Result<PackedScales, ArchError> {
        let trunk = self.blocks.iter_mut().filter_map(|b| if let FfnW::Moe(m) = &mut b.ffn { Some(&mut m.experts) } else { None });
        let all = trunk.chain(self.mtp.iter_mut().map(|m| &mut m.moe.experts));
        let experts: Vec<&mut SpkWeight> = all.filter(|w| w.format == TensorFormat::Mxfp4 as u32).collect();
        let planes = |w: &SpkWeight| w.bytes / w.stride_bytes.max(1) * (w.sub_offsets[2] - w.sub_offsets[1]);
        let Some(bytes) = experts.iter().map(|w| planes(w)).max() else { return Ok(PackedScales::default()) };
        let image = backend.alloc(bytes, MemClass::Scratch)?;
        let done = experts.into_iter().try_fold(PackedScales::default(), |mut sum, w| {
            if let Some(s) = backend.s2_pack(w, image.dev, true)? {
                sum.tensors += 1;
                sum.experts += s.experts as u64;
                sum.w1_far += s.w1_far as u64;
                sum.w2_far += s.w2_far as u64;
                sum.most_w1_far = sum.most_w1_far.max(s.most_w1_far);
                if s.usable != 0 {
                    sum.packed += 1;
                    // The planes took the place of the W1 scale planes.
                    w.aux = w.dev + w.sub_offsets[1];
                }
            }
            Ok(sum)
        });
        backend.free(image);
        done
    }

    /// Lever L1. The draft head is the LM head's rows at the shortlist's ids (the converter
    /// selects them), and the Q2 search runs row by row, so the draft head's Q2 copy is the LM
    /// head's copy at those rows: gathered here once (`layouts::q2_gather_rows`), not searched
    /// again, and written to device memory for the program's lifetime.
    fn enable_draft_screen(&mut self, backend: &mut dyn Backend, margin: f32, cap: u32) -> Result<bool, ArchError> {
        let b = &self.bufs;
        let (Some(m), Some((codes, params))) = (self.mtp.as_mut(), self.q2) else { return Ok(false) };
        let fits = b.mtp_cand_ids != 0 && (1..=DRAFT_SCREEN_CAP).contains(&cap) && margin.is_finite() && margin >= 0.0;
        // The Q2 tensors' own `n`/`k` count tiles and groups; the LM head's are rows and columns.
        let ((v, d), lm) = ((m.draft_head.n, m.draft_head.k), self.head);
        if !fits || v % 16 != 0 || v > DRAFT_SCREEN_MAX_VOCAB || d % 64 != 0 || d > DRAFT_SCREEN_MAX_D || d != lm.k {
            return Ok(false);
        }
        let read = |backend: &mut dyn Backend, at: Dev, bytes: u64| -> Result<Vec<u8>, ArchError> {
            let mut out = vec![0u8; bytes as usize];
            backend.read(at, &mut out)?;
            Ok(out)
        };
        let (lm_codes, lm_params) = (read(backend, codes.dev, codes.bytes)?, read(backend, params.dev, params.bytes)?);
        let ids: Vec<u32> = read(backend, m.shortlist, v as u64 * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if ids.iter().any(|&i| i >= lm.n) {
            return Err(ArchError::BadShape(format!("the shortlist names a row past the LM head's {}", lm.n)));
        }
        let (dc, dp) = q2_gather_rows(&lm_codes, &lm_params, d as usize, &ids);
        // Each copy is described like the LM head's tensor it was gathered from, at `v / 16` tiles.
        let mut put = |bytes: &[u8], like: SpkWeight| -> Result<SpkWeight, ArchError> {
            let buf = backend.alloc(bytes.len() as u64, MemClass::Scratch)?;
            backend.write(buf.dev, bytes)?;
            Ok(SpkWeight { dev: buf.dev, bytes: bytes.len() as u64, n: v / 16, ..like })
        };
        m.draft_q2 = Some((put(&dc, codes)?, put(&dp, params)?));
        self.draft_screen = Some(Screen { margin, cap });
        Ok(true)
    }
}

/// The architecture an artifact declares, with the routing the engine configures.
pub fn arch_from_store(store: &dyn WeightStore, router: &RouterConfig) -> Result<Arc<HybridArch>, ArchError> {
    Ok(Arc::new(HybridArch::from_store(store, routing_of(store, router)?)?))
}

/// [`arch_from_store`] with the windows `window` and the state ring they need
/// ([`HybridArch::with_window`]).
pub fn arch_with_window(store: &dyn WeightStore, router: &RouterConfig, window: WindowLimits) -> Result<Arc<HybridArch>, ArchError> {
    Ok(Arc::new(HybridArch::from_store(store, routing_of(store, router)?)?.with_window(window)))
}

fn routing_of(store: &dyn WeightStore, router: &RouterConfig) -> Result<Routing, ArchError> {
    match store.arch_id() {
        ArchId::NEMOCHONK_NANO => Ok(Routing::from_config(router)),
        ArchId::TINY_FIXTURE => Ok(Routing::unpruned()),
        other => Err(ArchError::Unsupported(format!("architecture id {:#x} is not a hybrid (see `model_from_store`)", other.0))),
    }
}

/// The ids of the special tokens every hybrid model shares.
pub const BOS: TokenId = 1;
pub const EOS: TokenId = 2;

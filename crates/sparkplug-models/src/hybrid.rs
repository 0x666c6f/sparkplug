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
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use serde_json::Value;
use sparkplug_core::arch::*;
use sparkplug_core::backend::lanes::{self, Fork};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{RouterConfig, MAX_ARENA_CONTEXT};
use sparkplug_core::error::ArchError;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::layouts::{int4_stride, mxfp8_stride, q2_gather_rows};
use sparkplug_core::numerics::{bf16_slice_to_f32, sigmoid};
use sparkplug_core::reference::k13::{DRAFT_SCREEN_BLOCKS, DRAFT_SCREEN_CAP, DRAFT_SCREEN_MAX_D, DRAFT_SCREEN_MAX_VOCAB};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};

use crate::{check_layouts, check_tensors, context, fits, scale};

/// The largest declared context the hybrid program can serve with a shared pool.
pub use sparkplug_core::engine::MAX_PAGED_CONTEXT as MAX_CONTEXT_CAP;
/// Ring entries per slot of the default windows (version 1's): the state before a step, and the
/// state after each of the `1 + K` rows of its window (K ≤ 2). [`HybridArch::with_window`] sets
/// longer windows over a longer ring.
pub const RING_ENTRIES: u8 = WindowLimits::V1.ring_entries;
/// The most candidates per row the Q2 screen hands to the exact rescore (scratch is sized for it).
pub const SCREEN_CAP: u32 = 512;
/// The most experts whose W2 is in the image at once while it is reordered: 53 MB of the nano's.
const W2_AT_ONCE: u64 = 32;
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
        if int("n_kv_heads")? != 1 {
            return Err(ArchError::Unsupported("DSA with more than one KV head".into()));
        }
        if int("gdp.n_qk_heads")? != int("gdp.n_v_heads")? {
            return Err(ArchError::Unsupported("GDP with different q/k and v head counts".into()));
        }
        let cap = if v["max_position_embeddings"].is_null() { MAX_ARENA_CONTEXT } else { MAX_CONTEXT_CAP };
        let (experts, max_context) = (int("moe.num_experts")?, context(&v, cap)?);
        Ok(HybridDims {
            d_model: int("dim")?,
            vocab: int("vocab_size")?,
            eps: scale(at("norm_eps"), "norm_eps", 1e-5)?,
            clamp: scale(at("squared_relu_tanh_clamp_scale"), "squared_relu_tanh_clamp_scale", 16.0)?,
            max_context,
            hidden: int("hidden_dim")?,
            attn_heads: int("n_heads")?,
            head_dim: int("head_dim")?,
            idx_heads: int("dsa.n_heads")?,
            idx_dim: int("dsa.head_dim")?,
            // There are no more positions to select.
            idx_topk: int("dsa.topk")?.min(max_context),
            gdp: GdpGeom {
                heads: int("gdp.n_qk_heads")?,
                key_dim: int("gdp.qk_head_dim")?,
                value_dim: int("gdp.v_head_dim")?,
                householder: int("gdp.num_householder")?,
            },
            experts,
            top_k: int("moe.num_experts_per_tok")?,
            // Without experts there is nothing to scale.
            routed_scale: if experts == 0 { 1.0 } else { scale(at("moe.routed_scale"), "moe.routed_scale", 1.0)? },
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
    /// K05 keeps a route that is one of the first `min_k`, or has less than `cum_mass` before it. So `cum_mass` has
    /// to be a number, and the two have to leave a token one route at least.
    fn check(&self) -> Result<(), ArchError> {
        if self.pruning && (self.cum_mass.is_nan() || (self.min_k == 0 && self.cum_mass <= 0.0)) {
            let why = format!("router pruning with min_k {} and cum_mass {}: no rule, or one that leaves a token no expert", self.min_k, self.cum_mass);
            return Err(ArchError::Unsupported(why));
        }
        Ok(())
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
        routing.check()?;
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
        arch.check_sizes()?;
        check_tensors(&arch, store)?;
        if let Some(m) = arch.mtp {
            // The next window begins with what the draft head picks. (With device residency the host has no list.)
            let ids = store.tensor(TensorRole::MtpShortlistIds, Some(m.layer))?.host.chunks_exact(4);
            let vocab = arch.dims.vocab;
            if let Some(id) = ids.map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).find(|id| *id >= vocab) {
                return Err(ArchError::BadShape(format!("the shortlist names token {id} of a vocabulary of {vocab}")));
            }
        }
        Ok(arch)
    }

    /// No size of a part that the model has is 0, and what they multiply to can be counted. The format says nothing
    /// about a size that is in no shape, and a tensor of no rows is as good to it as another.
    fn check_sizes(&self) -> Result<(), ArchError> {
        let (d, g) = (&self.dims, self.dims.gdp);
        let (gdp, mlp, dsa) = (self.n_gdp() > 0, self.has_ffn(FfnKind::Dense), self.kv_layers() > 0);
        let moe = self.has_ffn(FfnKind::Moe) || self.mtp.is_some();
        let sizes = [
            (true, "dim", d.d_model),
            (true, "vocab_size", d.vocab),
            (mlp, "hidden_dim", d.hidden),
            (dsa, "n_heads", d.attn_heads),
            (dsa, "head_dim", d.head_dim),
            (dsa, "dsa.n_heads", d.idx_heads),
            (dsa, "dsa.head_dim", d.idx_dim),
            (dsa, "dsa.topk", d.idx_topk),
            (gdp, "gdp.n_qk_heads", g.heads),
            (gdp, "gdp.qk_head_dim", g.key_dim),
            (gdp, "gdp.v_head_dim", g.value_dim),
            (gdp, "gdp.num_householder", g.householder),
            (moe, "moe.num_experts", d.experts),
            (moe, "moe.num_experts_per_tok", d.top_k),
            (moe, "moe.expert_hidden_dim", d.expert_hidden),
            (moe, "moe.expert_latent_dim", d.expert_latent),
        ];
        if let Some((_, name, _)) = sizes.into_iter().find(|(has, _, size)| *has && *size == 0) {
            return Err(ArchError::BadShape(format!("params.json: {name} is 0")));
        }
        if moe && d.top_k > d.experts {
            return Err(ArchError::BadShape(format!("params.json: a token goes to {} of {} experts", d.top_k, d.experts)));
        }
        if moe {
            // The groups of a pass have 32 places for each expert and one for each route of at most 8,192 rows
            // (`GroupsLayout`). Each of the two is less than half of what 32 bits count.
            fits("moe.num_experts", &[d.experts, 16])?;
            fits("moe.num_experts_per_tok", &[d.top_k, 4096])?;
        }
        fits("dim", &[d.d_model])?;
        fits("n_heads and head_dim", &[d.attn_heads, d.head_dim])?;
        fits("dsa.n_heads and dsa.head_dim", &[d.idx_heads, d.idx_dim])?;
        // The partial sums of the attention (`attn_parts`) for the largest step program of the device, in floats.
        let parts = smqa_parts_floats(SPK_STEP_ROWS.max(PART_ROWS), d.idx_topk.div_ceil(32), d.attn_heads, d.head_dim);
        if dsa && u32::try_from(parts).is_err() {
            let sizes = [d.attn_heads, d.head_dim, d.idx_topk];
            return Err(ArchError::BadShape(format!("params.json: n_heads, head_dim and dsa.topk {sizes:?} is more than this runtime counts")));
        }
        fits("gdp.n_qk_heads, gdp.num_householder and the larger head", &[g.heads, g.householder, g.key_dim.max(g.value_dim)])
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
/// positions, at least: a whole window, whose rows K12 sums as it sums one alone. A prefill pass has
/// one block per row.
const PART_ROWS: u32 = WindowLimits::MAX_ROWS;
/// Rows per entry of `mtp_row`.
const MTP_ROWS: u32 = 5;

/// What a cut between two blocks of a prefill pass has to keep of each row that a step program overwrites, in rows of
/// `d_model`: the three residual streams, the update that the next block adds to them, and the three taps of a drafter
/// that has them. It lies in `fin`, behind the rows of a step: nothing else is there before the pass has its readout.
const KEPT_ROWS: u32 = 7;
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

    fn reads_page_tables(&self) -> bool {
        true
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
            // The selection of a draft pass that has no indexer (`reuse_draft_selection`).
            add("mtp_sel", e * (d.idx_topk + SPK_DSA_EXTRA) as u64 * 4);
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

    /// The operands of the widest matrix among the classes the trunk has, for the rows of a pass.
    fn plan_for_fp8(&self, plan: &mut ScratchPlan, limits: &Limits, classes: PrefillFp8) {
        let d = &self.dims;
        let (gdp, dsa) = (self.n_gdp() > 0, self.n_dsa() > 0);
        let (dense, moe) = (self.has_ffn(FfnKind::Dense), self.has_ffn(FfnKind::Moe));
        let k = |class| match class {
            Fp8Class::GdpWqkvGate if gdp => d.d_model,
            Fp8Class::GdpOProj if gdp => d.gdp.o_dim(),
            Fp8Class::DsaQkvProj if dsa => d.d_model,
            Fp8Class::DsaOProj if dsa => d.attn_heads * d.head_dim,
            Fp8Class::MlpW1 if dense => d.d_model,
            Fp8Class::MlpW2 if dense => d.hidden,
            Fp8Class::MoeLatentUp if moe => d.expert_latent,
            Fp8Class::MoeSharedW1 if moe => d.d_model,
            Fp8Class::MoeSharedW2 if moe => d.expert_hidden,
            _ => 0,
        };
        let Some(widest) = classes.classes().map(k).filter(|&k| k > 0).max() else { return };
        let rows = limits.max_prefill_rows.max(most_step_rows(limits)) as u64;
        plan.buffers.push((FP8_SCRATCH.to_string(), SpkLinearArgs::fp8_operand_bytes(rows, widest)));
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
        }
        check_tensors(self, weights)?;
        check_layouts(self, weights)?;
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
        // `check_sizes` counted them for the device's programs. Another backend may have longer ones.
        let parts = scratch.buffers.get("attn_parts").map_or(0, |b| b.bytes / F32);
        let attn_parts_floats =
            u32::try_from(parts).map_err(|_| ArchError::Unsupported(format!("{parts} floats of attention scratch (at most {})", u32::MAX)))?;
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
            attn_parts_floats,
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
            pass_rows: scratch.buffers.get("xa").map_or(0, |b| (b.bytes / bf16_rows(1, self.dims.d_model)) as u32),
            step_rows: scratch.buffers.get("logits").map(|b| (b.bytes / (self.dims.vocab as u64 * F32)) as u32).unwrap_or(1),
            mtp_entries: scratch.buffers.get("mtp_row").map_or(SPK_MAX_BATCH, |b| (b.bytes / (MTP_ROWS as u64 * self.dims.d_model as u64 * BF16)) as u32),
            mtp_row: opt("mtp_row"),
            mtp_sel: opt("mtp_sel"),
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
            sampled_drafts: false,
            reuse_selection: false,
            dual: false,
            fp8: PrefillFp8::NONE,
            fp8_bytes: scratch.buffers.get(FP8_SCRATCH).map_or(0, |b| b.bytes),
            passed: RefCell::default(),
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
    /// Rows of the largest pass: those `xa` holds.
    pass_rows: u32,
    /// Rows `logits` and the candidate buffers hold: those of the largest step program.
    step_rows: u32,
    /// Entry capacity is independent of row capacity when windows have several rows.
    mtp_entries: u32,
    /// Five blocks of one row per entry: the commit row's residual after attention, its block
    /// input, a draft pass's output, and the two normed inputs of the drafter's FFN.
    mtp_row: Dev,
    /// i32 `[entries, topk + SPK_DSA_EXTRA]`.
    mtp_sel: Dev,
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
    /// The draft head draws for the entries that have draft records, and K14 samples the rows behind such
    /// drafts by the residual rule (`sparkplug_core::sampled_drafts`).
    sampled_drafts: bool,
    /// The drafter's passes j ≥ 1 take pass 0's selection and the drafts since (`SPK_DSA_EXTEND`).
    reuse_selection: bool,
    /// Dual stream (ADR-013 §3): a step's MoE blocks run their routed experts on the side lane, each
    /// if its lanes pass the gate ([`Self::two_lanes`]).
    dual: bool,
    /// K04's FP8 path (`--prefill-fp8`): the classes of matrices whose prefill calls ask for it, once the
    /// engine has enabled it, and the bytes of operand scratch the program was bound with.
    fp8: PrefillFp8,
    fp8_bytes: u64,
    /// Whether they passed: by the entries and rows of the pass, and the fork's place in the step.
    passed: RefCell<BTreeMap<(u32, u32, usize), bool>>,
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
    Prefill(&'a PrefillPass<'a>),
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
    /// Runs what `side` launches beside what `origin` launches, as the two lanes of a fork (ADR-013 §3), and
    /// joins them. Where lanes can run at the same time, these first have to pass the gate ([`Fork::check`]).
    /// `false`, and nothing launched, if they do not: the caller then runs its one-stream order.
    ///
    /// `fork` is the fork's place in the step. In every pass of as many entries and rows its lanes launch the
    /// same, so the gate is asked once: it allocates, and a warm step may not (docs/V2_SPEC_TREE.md, H-14).
    fn two_lanes(
        &self,
        pass: Pass,
        fork: usize,
        sink: &mut dyn Backend,
        side: impl Fn(&mut dyn Backend) -> Result<(), ArchError>,
        origin: impl Fn(&mut dyn Backend) -> Result<(), ArchError>,
    ) -> Result<bool, ArchError> {
        if sink.lanes_overlap() {
            let at = (pass.entries(), pass.rows(), fork);
            let known = self.passed.borrow().get(&at).copied();
            let passes = match known {
                Some(passes) => passes,
                None => {
                    let passes = Fork::record(sink.caps(), &side, &origin)?.check().is_ok();
                    self.passed.borrow_mut().insert(at, passes);
                    passes
                }
            };
            if !passes {
                return Ok(false);
            }
        }
        lanes::launch(sink, side, origin)?;
        Ok(true)
    }

    fn linear(&self, sink: &mut dyn Backend, pass: Pass, w: SpkWeight, x: Dev, y: Dev, epi: Epi) -> Result<(), ArchError> {
        self.linear_as(sink, pass, None, w, x, y, epi)
    }

    /// [`Self::linear`], with `class` for a matrix of the trunk that is of a class of `--prefill-fp8`: in a prefill
    /// pass, with the class enabled and operand scratch for the pass's rows, the call asks K04 for the FP8 tensor
    /// core. Which calls K04 then takes that way is its own rule ([`SpkLinearArgs::takes_fp8`]), which does not
    /// ask for the number of rows. A step never asks.
    #[allow(clippy::too_many_arguments)]
    fn linear_as(&self, sink: &mut dyn Backend, pass: Pass, class: Option<Fp8Class>, w: SpkWeight, x: Dev, y: Dev, epi: Epi) -> Result<(), ArchError> {
        let fp8 = matches!(pass, Pass::Prefill(_))
            && class.is_some_and(|c| self.fp8.contains(c))
            && SpkLinearArgs::fp8_operand_bytes(pass.rows() as u64, w.k) <= self.fp8_bytes;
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
            reserved: if fp8 { SPK_LINEAR_FP8 } else { 0 },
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

    /// K01 as a gather: the rows of a picture, each three times to `streams` or once to `plain`.
    fn picture_rows(&self, sink: &mut dyn Backend, counting: Dev, p: &PictureRows, (streams, plain): (Dev, Dev)) -> Result<(), ArchError> {
        let d = self.dims.d_model;
        let table = SpkWeight { dev: p.from, bytes: bf16_rows(p.rows, d), format: TensorFormat::RawBf16 as u32, n: p.rows, k: d, ..Default::default() };
        let a = SpkEmbedGatherArgs { ctl: self.control.ctl, ids: counting, table, streams, plain, rows: p.rows, d_model: d, ..Default::default() };
        sink.launch(&KernelCall::EmbedGather(&a))?;
        Ok(())
    }

    /// The trunk over `pass.rows()` rows, ending with the final readout in `fin`.
    fn trunk(&self, pass: Pass, track_mtp: bool, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.embed(pass, sink)?;
        self.run_blocks(pass, 0..self.blocks.len(), track_mtp, sink)
    }

    /// The input of the trunk: the embeddings of the rows of `pass` in `streams`.
    fn embed(&self, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let rows = pass.rows();
        if rows > b.pass_rows {
            return Err(ArchError::Unsupported(format!("a pass of {rows} rows (scratch holds {})", b.pass_rows)));
        }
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
        if let Pass::Prefill(prefill) = pass {
            // Over the three rows that K01 wrote for each `[IMG]`.
            for p in prefill.pictures().trunk {
                self.picture_rows(sink, prefill.pictures().counting, p, (b.streams + bf16_rows(3 * p.first, dm.d_model), 0))?;
            }
        }
        Ok(())
    }

    /// The blocks `run` of the trunk, and the readout behind the last one. `streams` and `upd` are as the block
    /// before them left them.
    fn run_blocks(&self, pass: Pass, run: Range<usize>, track_mtp: bool, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let rows = pass.rows();
        // The update that the block before left. (Only a step forks, and only a prefill pass begins behind a block.)
        let left = |blk: &BoundBlock| Update::Whole(blk.ffn_rn.map_or(blk.mixer_gains, |(_, g)| g));
        let mut pending: Option<Update> = run.start.checked_sub(1).map(|before| left(&self.blocks[before]));
        let fusion = self.mtp.as_ref().filter(|_| track_mtp).and_then(|m| m.fusion.as_ref());
        for (index, blk) in self.blocks.iter().enumerate().take(run.end).skip(run.start) {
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
                let forked = self.two_lanes(
                    pass,
                    index,
                    sink,
                    |side| self.moe_routed(m, pass, MoeIo { routed_x: b.xb, shared_x: b.xa, resid: None, out: b.upd, ctl: pass.ctl(c) }, side),
                    |origin| {
                        self.mixer(blk, pass, origin)?;
                        self.resid(origin, rows, Some(Update::Whole(blk.mixer_gains)), (g.read, norm, b.xa), None)?;
                        self.linear(origin, pass, m.shared_w1, b.xa, b.shared_h, Epi::ClampedRelu2)?;
                        self.linear(origin, pass, m.shared_w2, b.shared_h, b.shared_y, Epi::F32)
                    },
                )?;
                if forked {
                    pending = Some(Update::Split(g));
                    continue;
                }
            }
            self.mixer(blk, pass, sink)?;
            pending = Some(Update::Whole(blk.mixer_gains));
            let Some((norm, g)) = blk.ffn_rn else { continue };
            self.resid(sink, rows, pending.take(), (g.read, norm, b.xa), None)?;
            match &blk.ffn {
                FfnW::None => unreachable!("an FFN read without an FFN"),
                FfnW::Dense { w1, w2 } => {
                    self.linear_as(sink, pass, Some(Fp8Class::MlpW1), *w1, b.xa, b.mlp_h, Epi::ClampedRelu2)?;
                    self.linear_as(sink, pass, Some(Fp8Class::MlpW2), *w2, b.mlp_h, b.upd, Epi::None)?;
                }
                FfnW::Moe(m) => self.moe(m, pass, MoeIo { routed_x: b.xb, shared_x: b.xa, resid: None, out: b.upd, ctl: pass.ctl(c) }, sink)?,
            }
            pending = Some(Update::Whole(g));
        }
        if run.end < self.blocks.len() {
            return Ok(());
        }
        self.resid(sink, rows, pending, (self.readout, self.final_norm, b.fin), None)
    }

    /// The blocks before cut `cut` of `of` in a prefill pass, so that the parts take about the same time.
    fn blocks_before(&self, pass: PrefillPass<'_>, cut: u32, of: u32) -> usize {
        // Tenths of the time that a mixer or an FFN takes a row of the served model, in proportion to each other
        // (kernel times of 8,191 rows). K11 scans the keys of all positions before a row: as much again for every
        // 32,768 of them.
        let behind = pass.prompts().iter().map(|p| p.len as u64 * (p.start + p.len as u64 / 2)).sum::<u64>() / pass.rows() as u64;
        let time = |blk: &BoundBlock| {
            let mixer = if matches!(blk.mixer, MixerW::Dsa { .. }) { 40 + behind * 40 / 32_768 } else { 22 };
            mixer + [0, 17, 30][matches!(blk.ffn, FfnW::Dense { .. }) as usize + 2 * matches!(blk.ffn, FfnW::Moe(_)) as usize]
        };
        let whole: u64 = self.blocks.iter().map(time).sum();
        let (mut sum, mut n) = (0, 0);
        // A block belongs to the part that has the middle of it. Every part has one.
        while n < self.blocks.len() && (2 * sum + time(&self.blocks[n])) * (of as u64) < 2 * whole * cut as u64 {
            sum += time(&self.blocks[n]);
            n += 1;
        }
        n.max(cut as usize).min(self.blocks.len().saturating_sub((of - cut) as usize))
    }

    /// Copies what a step program overwrites of a prefill pass that is cut to where it leaves it alone, or back.
    fn keep(&self, pass: PrefillPass<'_>, taps: bool, back: bool, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, d) = (&self.bufs, self.dims.d_model);
        let rows = pass.rows().min(b.step_rows);
        let hcat = self.mtp.as_ref().filter(|_| taps).and_then(|m| m.fusion.as_ref()).map(|f| f.hcat);
        let mut at = b.fin + bf16_rows(b.step_rows, d);
        for (from, width) in [(Some(b.streams), 3), (Some(b.upd), 1), (hcat, 3)] {
            let Some(from) = from else { continue };
            let bytes = bf16_rows(width * rows, d);
            let (live, kept) = (BufSlice { dev: from, bytes }, BufSlice { dev: at, bytes });
            let (dst, src) = if back { (live, kept) } else { (kept, live) };
            sink.copy(dst, src)?;
            at += bytes;
        }
        Ok(())
    }

    fn mixer(&self, blk: &BoundBlock, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let rows = pass.rows();
        match &blk.mixer {
            MixerW::Gdp { ring_offset, wqkv, decay_beta, conv, decay_params, o_norm, o_proj } => {
                self.linear_as(sink, pass, Some(Fp8Class::GdpWqkvGate), *wqkv, b.xa, b.gdp_u, Epi::None)?;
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
                self.linear_as(sink, pass, Some(Fp8Class::GdpOProj), *o_proj, b.gdp_o, b.upd, Epi::None)
            }
            MixerW::Dsa { kv_layer, qkv, o_proj, wq_b, wk_wp, q_norm, k_norm } => {
                let attn = Attn { kv_layer: *kv_layer, wk_wp: *wk_wp, q_norm: *q_norm, k_norm: *k_norm, norm_ops: 0 };
                self.linear_as(sink, pass, Some(Fp8Class::DsaQkvProj), *qkv, b.xa, b.qkv, Epi::None)?;
                self.dsa_index(sink, pass, pass.at(), &attn, SPK_DSA_APPEND)?;
                self.linear(sink, pass, *wq_b, b.x_ln, b.q_idx, Epi::None)?;
                self.dsa_index(sink, pass, pass.at(), &attn, SPK_DSA_TOPK)?;
                self.attend(sink, pass, *kv_layer, (b.sel, dm.idx_topk))?;
                self.linear_as(sink, pass, Some(Fp8Class::DsaOProj), *o_proj, b.attn, b.upd, Epi::None)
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
            window: 0,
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

    /// K12 over `pass.rows()` rows: the queries from `qkv`, the selection of `topk` slots a row from `sel`,
    /// the result into `attn`. A prefill hands it no `parts`: K12 would split a row's sum over more blocks the fewer rows a
    /// segment has, which is another order of the sum, and how many rows are left for a segment is up to the
    /// other prompts of the pass.
    fn attend(&self, sink: &mut dyn Backend, pass: Pass, kv_layer: u32, (sel, topk): (Dev, u32)) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        let att = SpkSmqaArgs {
            qkv: b.qkv,
            sel,
            out: b.attn,
            ctl: pass.ctl(c),
            slot: c.slot,
            rows: pass.rows(),
            kv_layer,
            heads: dm.attn_heads,
            head_dim: dm.head_dim,
            topk,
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
                    parts: 0,
                    parts_floats: 0,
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
        self.linear_as(sink, pass, Some(Fp8Class::MoeSharedW1), m.shared_w1, io.shared_x, b.shared_h, Epi::ClampedRelu2)?;
        self.linear_as(sink, pass, Some(Fp8Class::MoeSharedW2), m.shared_w2, b.shared_h, io.out, Epi::Add(b.lat_up))
    }

    /// The routed half of a MoE block: [`Self::moe_experts`], then `latent_up` into `lat_up`
    /// (plus `io.resid` if any). It reads `io.routed_x` (and `io.resid`) and the control block's
    /// route count (an atomic add, K05) and writes only the router's and the experts' own
    /// buffers: what the dual-stream order runs beside the mixer.
    fn moe_routed(&self, m: &MoeW, pass: Pass, io: MoeIo, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.moe_experts(m, pass, io, sink)?;
        self.linear_as(sink, pass, Some(Fp8Class::MoeLatentUp), m.latent_up, self.bufs.lat_out, self.bufs.lat_up, io.resid.map_or(Epi::None, Epi::Add))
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
            flags: if matches!(pass, Pass::Prefill(_)) { SPK_EXPERT_PREFILL } else { 0 },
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
        // The rule is one of K14's sampling from the screen's candidates.
        let ops = if self.sampled_drafts && candidates && ops & SPK_SV_SAMPLE != 0 { ops | SPK_SV_COUPLED } else { ops };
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

    /// The rows of a window at most: the state ring has an entry for each beside the one before them, and the
    /// control block a place for the token of each.
    fn window_rows(&self) -> u32 {
        self.ring_entries.saturating_sub(1).min(WindowLimits::MAX_ROWS)
    }

    fn drafter(&self, d: Drafter) -> Result<Option<(&MtpW, u8)>, ArchError> {
        match (d, &self.mtp) {
            (Drafter::Off, _) => Ok(None),
            (_, None) => Err(ArchError::Unsupported("the artifact has no MTP drafter".into())),
            (Drafter::Draft(n), Some(_)) if 1 + n as u32 > self.window_rows() => {
                Err(ArchError::Unsupported(format!("{n} drafts (at most {})", self.window_rows().saturating_sub(1))))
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
        self.mtp_input(m, pass, first, ids, hidden, sink)?;
        self.mtp_kv(m, pass, at, sink)
    }

    /// The drafter's block input (`upd`) for `pass.rows()` rows: the embeddings of the ids at
    /// `ids` paired with the hidden vectors at `hidden`, through `eagle`. Of a prefill, the rows behind which a
    /// picture's row comes are paired with that one; `first` is as in [`Self::mtp_append`].
    fn mtp_input(&self, m: &MtpW, pass: Pass, first: u32, ids: Ids, hidden: Dev, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, dm) = (&self.bufs, &self.dims);
        let rows = pass.rows();
        // The trunk is done with its wide residual: its three rows per row hold the embeddings and
        // the pair.
        let (emb, pair) = (b.streams, b.streams + bf16_rows(rows, dm.d_model));
        self.embed_plain(sink, ids, self.embed, emb, rows)?;
        if let Pass::Prefill(run) = pass {
            for p in run.pictures().drafter.iter().filter(|p| (first..first + rows).contains(&p.first)) {
                self.picture_rows(sink, run.pictures().counting, p, (0, emb + bf16_rows(p.first - first, dm.d_model)))?;
            }
        }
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
        self.attend(sink, pass, m.kv_layer, (b.sel, self.dims.idx_topk))?;
        self.linear(sink, pass, m.o_proj, b.attn, b.xb, Epi::Add(b.upd))
    }

    /// The attention of draft pass `j ≥ 1` without an indexer, from the block's input in `upd`: K11 writes the KV
    /// row and extends what the commit row of the entry's `window` rows selected by the drafts so far.
    /// The key it leaves out is of a position the next window's pass writes before anything reads it.
    fn mtp_attend_extended(&self, m: &MtpW, one: Pass, window: u32, j: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, c, dm) = (&self.bufs, &self.control, &self.dims);
        self.norm(sink, one.rows(), b.upd, m.attn_norm, b.xa)?;
        self.linear(sink, one, m.qkv, b.xa, b.qkv, Epi::None)?;
        let a = SpkDsaIndexArgs {
            qkv: b.qkv,
            x: b.sel,
            sel: b.mtp_sel,
            ctl: c.ctl,
            slot: c.slot,
            start_position: j as u64 - 1,
            ops: SPK_DSA_EXTEND,
            rows: one.rows(),
            kv_layer: m.kv_layer,
            topk: dm.idx_topk,
            from_ctl: 1,
            row_sel: SPK_ROWS_ALL,
            q_heads: dm.attn_heads,
            head_dim: dm.head_dim,
            idx_heads: dm.idx_heads,
            idx_dim: dm.idx_dim,
            entry_rows: one.entry_rows(),
            window,
            ..Default::default()
        };
        sink.launch(&KernelCall::DsaIndex(&a))?;
        self.attend(sink, one, m.kv_layer, (b.mtp_sel, dm.idx_topk + SPK_DSA_EXTRA))?;
        self.linear(sink, one, m.o_proj, b.attn, b.xb, Epi::Add(b.upd))
    }

    /// Block `i` of `mtp_row`: a row per entry of `one`.
    fn mtp_rows(&self, one: Pass, i: u32) -> Dev {
        self.bufs.mtp_row + bf16_rows(i * one.entries(), self.dims.d_model)
    }

    /// The drafter's latent MoE for one row per entry, from the residual after attention `r1` and
    /// the block's input `h`, into the block's output: the shared expert on the normed residual,
    /// the routed experts on the normed input, `r1` added. `beside` is what computes `r1` for draft
    /// `j` (the attention of a pass j ≥ 1; nothing at j = 0), launched first.
    ///
    /// With dual stream (ADR-013 §3) the routed experts need only `h`: they run on the side lane
    /// from their input norm to the experts' output, beside `beside`, the FFN read and the shared
    /// expert's first matrix. `latent_up`, which adds `r1`, and the second matrix follow the
    /// join. Every launch computes what it computes in one stream, so the draft is the same.
    fn mtp_ffn(
        &self,
        m: &MtpW,
        one: Pass,
        j: u8,
        (r1, h): (Dev, Dev),
        beside: &dyn Fn(&mut dyn Backend) -> Result<(), ArchError>,
        sink: &mut dyn Backend,
    ) -> Result<(), ArchError> {
        let (b, rows) = (&self.bufs, one.rows());
        let (out, shared_x, routed_x) = (self.mtp_rows(one, 2), self.mtp_rows(one, 3), self.mtp_rows(one, 4));
        let io = MoeIo { routed_x, shared_x, resid: Some(r1), out, ctl: 0 };
        let forked = self.dual
            && self.two_lanes(
                one,
                self.blocks.len() + j as usize,
                sink,
                |side| {
                    self.norm(side, rows, h, m.moe.shortcut_norm, routed_x)?;
                    self.moe_experts(&m.moe, one, io, side)
                },
                |origin| {
                    beside(origin)?;
                    self.norm(origin, rows, r1, m.ffn_norm, shared_x)?;
                    self.linear(origin, one, m.moe.shared_w1, shared_x, b.shared_h, Epi::ClampedRelu2)
                },
            )?;
        if !forked {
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
            if self.sampled_drafts {
                a.ops |= SPK_HEAD_DRAW;
            }
        }
        sink.launch(&KernelCall::HeadScreen(&a))?;
        Ok(())
    }

    /// Drafts `1 … n − 1`, after K14 advanced the control block: pass `j` pairs the previous
    /// pass's normed output (`xa`) with the embedding of draft `j − 1` (`window_ids[j]`) at position
    /// `ctl->position + j − 1`. The KV rows it writes are beyond the context: the next window's
    /// pass writes them again from what was sampled. The windows had `window` rows.
    fn mtp_more_drafts(&self, m: &MtpW, one: Pass, window: u32, n: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let b = &self.bufs;
        for j in 1..n {
            let at = KvAt::FromCtl(j as u64 - 1);
            self.mtp_input(m, one, 0, self.ctl_field(SpkStepCtl::window_id_offset(j as usize)), b.xa, sink)?;
            let attention = |sink: &mut dyn Backend| -> Result<(), ArchError> {
                if self.reuse_selection {
                    return self.mtp_attend_extended(m, one, window, j, sink);
                }
                self.mtp_kv(m, one, at, sink)?;
                self.mtp_attend(m, one, at, sink)
            };
            self.mtp_ffn(m, one, j, (b.xb, b.upd), &attention, sink)?;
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
            self.mtp_ffn(m, one, 0, (r1, h), &|_| Ok(()), sink)?;
            self.mtp_head(m, one, 0, sink)?;
            self.mtp_more_drafts(m, one, pass.rows() / pass.entries(), drafts, sink)?;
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

    fn takes_pictures(&self) -> bool {
        true
    }

    fn emit_prefill_pass(&self, prefill: PrefillPass<'_>, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.emit_prefill_parts(prefill, PassParts { first: 0, end: 1, of: 1 }, sink)
    }

    fn prefill_parts(&self) -> u32 {
        let fits = self.bufs.pass_rows >= self.bufs.step_rows * (1 + KEPT_ROWS);
        if fits {
            self.blocks.len().max(1) as u32
        } else {
            1
        }
    }

    fn emit_prefill_parts(&self, prefill: PrefillPass<'_>, parts: PassParts, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let PassParts { first, end, of } = parts;
        if first >= end || end > of || of > self.prefill_parts().max(1) {
            return Err(ArchError::Unsupported(format!("parts {first}..{end} of {of} of a prefill pass")));
        }
        // One prompt that feeds the drafter is enough for the trunk to capture the taps, of all rows at once.
        let track_mtp = prefill.prompts().iter().any(|p| p.mtp);
        let pass = Pass::Prefill(&prefill);
        match first {
            0 => self.embed(pass, sink)?,
            _ => self.keep(prefill, track_mtp, true, sink)?,
        }
        self.run_blocks(pass, self.blocks_before(prefill, first, of)..self.blocks_before(prefill, end, of), track_mtp, sink)?;
        if end < of {
            return self.keep(prefill, track_mtp, false, sink);
        }
        // Row r pairs with the token after it in its own prompt.
        let successors = self.control.ids + if prefill.prompts().len() == 1 { 4 } else { prefill.rows() as u64 * 4 };
        for (first, run) in prefill.mtp_runs() {
            let Some(m) = &self.mtp else { return Err(ArchError::Unsupported("the artifact has no MTP drafter".into())) };
            let ids = Ids::consecutive(successors + first as u64 * 4);
            self.mtp_append(m, Pass::Prefill(&run), first, KvAt::Prefill, ids, sink)?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (entries, window) = (shape.entries as u32, 1 + shape.k as u32);
        if window > self.window_rows() {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, self.window_rows().saturating_sub(1))));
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

    fn enable_sampled_drafts(&mut self) -> bool {
        // The draft is drawn from the draft screen's candidates, and K14 holds it against the LM head's.
        self.sampled_drafts = self.mtp.is_some() && self.draft_screen.is_some() && self.screen.is_some();
        self.sampled_drafts
    }

    fn reuse_draft_selection(&mut self) -> bool {
        self.reuse_selection = self.mtp.is_some();
        self.reuse_selection
    }

    fn enable_dual_stream(&mut self) -> bool {
        self.dual = self.blocks.iter().any(|blk| matches!(blk.ffn, FfnW::Moe(_)) && blk.ffn_rn.is_some());
        self.dual
    }

    /// The trunk's matrices only: the drafter's layer keeps K04 as it is.
    fn enable_prefill_fp8(&mut self, classes: PrefillFp8) -> PrefillFp8 {
        let mut has = vec![];
        for blk in &self.blocks {
            match blk.mixer {
                MixerW::Gdp { .. } => has.extend([Fp8Class::GdpWqkvGate, Fp8Class::GdpOProj]),
                MixerW::Dsa { .. } => has.extend([Fp8Class::DsaQkvProj, Fp8Class::DsaOProj]),
            }
            match blk.ffn {
                FfnW::None => {}
                FfnW::Dense { .. } => has.extend([Fp8Class::MlpW1, Fp8Class::MlpW2]),
                FfnW::Moe(_) => has.extend([Fp8Class::MoeLatentUp, Fp8Class::MoeSharedW1, Fp8Class::MoeSharedW2]),
            }
        }
        self.fp8 = if self.fp8_bytes > 0 { classes.and(PrefillFp8::of(&has)) } else { PrefillFp8::NONE };
        self.fp8
    }

    /// The trunk's experts, if the recipe has them in MXFP4, and the drafter's, one tensor after the
    /// other through one image. A tensor the backend does not find usable stays as it is.
    fn pack_scales(&mut self, backend: &mut dyn Backend) -> Result<PackedScales, ArchError> {
        // Packed scales lie elsewhere: the gate has to see the experts again.
        self.passed.get_mut().clear();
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

    /// The trunk's experts and the drafter's, one tensor after the other through one image, unless the trunk has
    /// others than MXFP4: the drafter's alone do not pay for the reordering, and recipe `w25` stays as it is.
    fn store_w2_columns(&mut self, backend: &mut dyn Backend) -> Result<W2Columns, ArchError> {
        let trunk = self.blocks.iter_mut().filter_map(|b| if let FfnW::Moe(m) = &mut b.ffn { Some(&mut m.experts) } else { None });
        let mut experts: Vec<&mut SpkWeight> = trunk.collect();
        if experts.is_empty() || experts.iter().any(|w| w.format != TensorFormat::Mxfp4 as u32) {
            return Ok(W2Columns::default());
        }
        // W2 lies in another order: the gate has to see the experts again.
        self.passed.get_mut().clear();
        experts.extend(self.mtp.iter_mut().map(|m| &mut m.moe.experts));
        experts.retain(|w| w.format == TensorFormat::Mxfp4 as u32 && w.aux == 0);
        let w2 = |w: &SpkWeight| w.stride_bytes - w.sub_offsets[2];
        let Some(bytes) = experts.iter().map(|w| w2(w) * (w.bytes / w.stride_bytes.max(1)).min(W2_AT_ONCE)).max() else { return Ok(W2Columns::default()) };
        let image = backend.alloc(bytes, MemClass::Scratch)?;
        let done = experts.into_iter().try_fold(W2Columns::default(), |mut sum, w| {
            if let Some(s) = backend.w2_columns(w, image.dev, bytes)? {
                sum.tensors += 1;
                sum.experts += s.experts as u64;
                sum.far_rows += s.far_rows as u64;
                sum.crowded += s.crowded as u64;
                if s.aux != 0 {
                    sum.stored += 1;
                    w.aux = s.aux as u64;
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

#[cfg(test)]
mod tests {
    //! The forks of a step (ADR-013 §3) on a device that runs their lanes in any order, and the gate in
    //! front of them.
    use std::cell::Cell;
    use std::collections::{BTreeSet, VecDeque};
    use std::sync::OnceLock;

    use sparkplug_core::backend::lanes::{ir, touches, MEMORY, STATE};
    use sparkplug_core::error::{BackendError, WeightError};
    use sparkplug_core::reference::ReferenceBackend;
    use sparkplug_core::weights::{HostRegion, Residency, TensorDesc};
    use sparkplug_format::convert::inventory::{self, Dims};
    use sparkplug_format::image::desc;
    use sparkplug_format::MemStore;

    use super::*;

    const RECIPES: [RecipeId; 2] = [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4];

    /// All memory, allocation by allocation.
    type Image = Vec<Vec<u8>>;

    /// Bytes that are the same in every run. No number made of them is zero, large, or a mapped address.
    fn noise(seed: u64, bytes: u64) -> Vec<u8> {
        let mut x = 0x9E37_79B9_7F4A_7C15 ^ seed;
        let next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            0x10 | (x as u8 & 0x2F)
        };
        std::iter::repeat_with(next).take(bytes as usize).collect()
    }

    /// The reference kernels behind two streams. What the lanes of a fork launch waits for the join, and runs
    /// there in the order `turns` says: bit i is whether the side lane has turn i.
    struct TwoStreams {
        inner: ReferenceBackend,
        turns: u64,
        /// Whether they overlap, for all the program knows.
        overlap: bool,
        /// How often the gate was asked: nothing else in a step looks at the capabilities.
        asked: Cell<usize>,
        /// Hold what runs to [`touches`]; the families held so far.
        hold: Option<BTreeSet<&'static str>>,
        memory: Vec<Buf>,
        /// Where a launch may reach: the allocations and the weights.
        places: Vec<HostRegion>,
        lanes: Option<[VecDeque<OwnedCall>; 2]>,
        side: bool,
        /// Launches, forks and joins, as they were issued.
        log: Vec<String>,
    }

    impl TwoStreams {
        fn new() -> TwoStreams {
            let inner = ReferenceBackend::new();
            let asked = Cell::new(0);
            TwoStreams { inner, turns: 0, overlap: true, asked, hold: None, memory: vec![], places: vec![], lanes: None, side: false, log: vec![] }
        }

        /// One that records what it is given and runs nothing.
        fn on_paper(places: &[HostRegion]) -> TwoStreams {
            let mut device = TwoStreams { places: places.to_vec(), ..TwoStreams::new() };
            device.inner.begin_graph().unwrap();
            device
        }

        fn image(&self) -> Image {
            self.memory.iter().map(|b| self.inner.mem().read(b.dev, b.bytes as usize).unwrap()).collect()
        }

        fn put(&mut self, image: &Image) {
            for (b, bytes) in self.memory.iter().zip(image) {
                self.inner.mem_mut().write(b.dev, bytes).unwrap();
            }
        }

        /// The parts of the allocations that `ranges` cover. The state is one range, wherever it lies.
        fn covered(&self, ranges: &[ir::Range]) -> Vec<(usize, std::ops::Range<usize>)> {
            let of = |r: &ir::Range| {
                let r = *r;
                self.memory.iter().enumerate().filter_map(move |(i, b)| {
                    let (start, end) = match r.res {
                        STATE if b.class == MemClass::State => (0, b.bytes),
                        STATE => return None,
                        _ => (r.start.max(b.dev) - b.dev, r.end.clamp(b.dev, b.dev + b.bytes) - b.dev),
                    };
                    (start < end).then_some((i, start as usize..end as usize))
                })
            };
            ranges.iter().flat_map(of).collect()
        }

        /// Runs `call`, then once more with noise in all that `n` does not say it reads. It has to write the
        /// same bytes, where `n` says and nowhere else.
        fn run_held(&mut self, call: &KernelCall<'_>, n: &ir::Node) -> Result<(), BackendError> {
            let before = self.image();
            self.inner.launch(call)?;
            let after = self.image();
            let mut noisy: Image = self.memory.iter().zip(0..).map(|(b, i)| noise(!i, b.bytes)).collect();
            for (b, bytes) in self.memory.iter().zip(&mut noisy).filter(|(b, _)| b.class == MemClass::Control) {
                // The reference K05 writes a control block back whole, with zeros for its padding.
                let blocks = bytes.chunks_exact_mut(SpkStepCtl::BYTES).take(b.bytes as usize / SpkStepCtl::BYTES);
                blocks.for_each(|c| c.copy_from_slice(&SpkStepCtl::from_bytes(c).to_bytes()));
            }
            for (i, r) in self.covered(&n.reads) {
                noisy[i][r.clone()].copy_from_slice(&before[i][r]);
            }
            self.put(&noisy);
            self.inner.launch(call)?;
            let again = self.image();
            self.put(&after);
            let (mut before, mut noisy) = (before, noisy);
            for (i, p) in self.covered(&n.writes).into_iter().flat_map(|(i, r)| r.map(move |p| (i, p))) {
                let untouched = after[i][p] == before[i][p] && again[i][p] == noisy[i][p];
                assert!(untouched || after[i][p] == again[i][p], "{} reads more than the table says", call.family());
                (before[i][p], noisy[i][p]) = (after[i][p], again[i][p]);
            }
            assert!(before == after && noisy == again, "{} writes more than the table says", call.family());
            Ok(())
        }

        fn run(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
            match (&mut self.hold, touches(call)) {
                (Some(held), Some(n)) => {
                    held.insert(call.family());
                    self.run_held(call, &n)
                }
                _ => self.inner.launch(call),
            }
        }
    }

    impl Backend for TwoStreams {
        fn caps(&self) -> &DeviceCaps {
            self.asked.set(self.asked.get() + 1);
            self.inner.caps()
        }
        fn lanes_overlap(&self) -> bool {
            self.overlap
        }
        fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
            self.log.push(format!("{call:?}"));
            // The table names nothing beyond a buffer: for what lies there the gate would refuse a fork.
            let named = touches(call).into_iter().flat_map(|n| n.reads.into_iter().chain(n.writes)).filter(|r| r.res == MEMORY);
            for r in named {
                let within = self.places.iter().any(|p| p.addr <= r.start && r.end <= p.addr + p.bytes);
                assert!(within, "{}: [{:#x}, {:#x}) is in no buffer", call.family(), r.start, r.end);
            }
            let Some(lanes) = &mut self.lanes else { return self.run(call) };
            lanes[self.side as usize].push_back(OwnedCall::of(call));
            Ok(())
        }
        fn fork(&mut self) -> Result<(), BackendError> {
            self.log.push("fork".into());
            self.lanes = Some(Default::default());
            Ok(())
        }
        fn lane(&mut self, side: bool) -> Result<(), BackendError> {
            self.side = side;
            Ok(())
        }
        fn join(&mut self) -> Result<(), BackendError> {
            self.log.push("join".into());
            let ([mut origin, mut side], mut turns) = (self.lanes.take().unwrap(), self.turns);
            let fork = Fork { side: side.iter().copied().collect(), origin: origin.iter().copied().collect() };
            assert!(!self.overlap || fork.check().is_ok(), "launched, and refused by the gate: {:?}", fork.check());
            loop {
                let (first, then) = if turns & 1 != 0 { (&mut side, &mut origin) } else { (&mut origin, &mut side) };
                let Some(c) = first.pop_front().or_else(|| then.pop_front()) else { return Ok(()) };
                self.run(&c.as_call())?;
                turns = turns.rotate_right(1);
            }
        }
        fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
            let buf = self.inner.alloc(bytes, class)?;
            self.memory.push(buf);
            self.places.push(HostRegion { addr: buf.dev, bytes });
            Ok(buf)
        }
        fn free(&mut self, buf: Buf) {
            self.memory.retain(|b| *b != buf);
            self.inner.free(buf);
        }
        fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
            self.places.push(region);
            self.inner.adopt(region, read_only)
        }
        fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
            self.inner.copy(dst, src)
        }
        fn begin_graph(&mut self) -> Result<(), BackendError> {
            self.inner.begin_graph()
        }
        fn end_graph(&mut self) -> Result<GraphId, BackendError> {
            self.inner.end_graph()
        }
        fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
            self.inner.run_graph(g)
        }
        fn sync(&mut self) -> Result<(), BackendError> {
            self.inner.sync()
        }
        fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
            self.inner.write(dst, data)
        }
        fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
            self.inner.read(src, out)
        }
    }

    /// The side lane first, the origin first, then orders in which they take turns.
    fn orders() -> impl Iterator<Item = u64> {
        [!0, 0].into_iter().chain((1..100).map(|i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
    }

    fn forks(log: &[String]) -> usize {
        log.iter().filter(|e| *e == "fork").count()
    }

    /// The tiny fixture with experts behind both of its mixers: the tensors that its first block, a GDP mixer
    /// with a dense FFN, lacks for them are its second one's. In the reference model 20 of the 28 blocks with
    /// experts have a GDP mixer.
    struct Fixture {
        made: MemStore,
        params: Vec<u8>,
    }

    impl Fixture {
        fn of(recipe: RecipeId) -> &'static Fixture {
            static MADE: [OnceLock<Fixture>; 2] = [const { OnceLock::new() }; 2];
            MADE[(recipe == RecipeId::MXFP4) as usize].get_or_init(|| {
                let dir = tempfile::tempdir().unwrap();
                let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
                let made = MemStore::from_bytes(&std::fs::read(&report.output).unwrap()).unwrap();
                let mut params: Value = serde_json::from_slice(made.metadata(MetaKind::Params).unwrap()).unwrap();
                assert_eq!(params["hybrid_layer_pattern"], "M-*E");
                params["hybrid_layer_pattern"] = "ME*E".into();
                Fixture { made, params: params.to_string().into_bytes() }
            })
        }
    }

    impl WeightStore for Fixture {
        fn arch_id(&self) -> ArchId {
            self.made.arch_id()
        }
        fn recipe(&self) -> RecipeId {
            self.made.recipe()
        }
        fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
            self.made.tensor(role, layer).or_else(|e| if layer == Some(0) { self.made.tensor(role, Some(1)) } else { Err(e) })
        }
        fn tensors(&self) -> &[TensorDesc] {
            self.made.tensors()
        }
        fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
            if kind == MetaKind::Params {
                Some(&self.params)
            } else {
                self.made.metadata(kind)
            }
        }
        fn residency(&self) -> Residency {
            self.made.residency()
        }
        fn total_bytes(&self) -> u64 {
            self.made.total_bytes()
        }
        fn payload_region(&self) -> HostRegion {
            self.made.payload_region()
        }
    }

    /// Steps of the fixture's program, over slots whose state is made up.
    struct Rig {
        store: &'static Fixture,
        arch: Arc<HybridArch>,
        scratch: ScratchMap,
        shape: StepShape,
        device: TwoStreams,
        /// The memory every run starts with.
        start: Image,
    }

    impl Rig {
        fn new(recipe: RecipeId, entries: u8, k: u8) -> Rig {
            let (store, mut device) = (Fixture::of(recipe), TwoStreams::new());
            device.adopt(store.payload_region(), true).unwrap();
            let arch = arch_from_store(store, &RouterConfig::default()).unwrap();
            let limits = Limits { max_prefill_rows: 1, max_step_rows: 3, max_step_entries: 3, max_program_rows: 9, max_context: 64 };
            let mut scratch = ScratchMap::default();
            for (name, bytes) in arch.scratch_plan(&limits).buffers {
                scratch.buffers.insert(name, device.alloc(bytes, MemClass::Scratch).unwrap());
            }
            let (mut blocks, mut records) = (vec![], vec![]);
            let (g, capacity) = (arch.state_geometry(), limits.max_context as u64);
            for e in 0..entries as u32 {
                let window_ids = std::array::from_fn(|i| 20 + 7 * e + i as u32);
                let block = SpkStepCtl { slot_id: e, position: 24 + e as u64, rows: 1 + k as u32, k_drafts: k as u32, window_ids, ..Default::default() };
                blocks.extend(block.to_bytes());
                let mut state = |bytes: u64| device.alloc(bytes, MemClass::State).unwrap().dev;
                let ring = state(g.ring_entries as u64 * g.recurrent_bytes);
                let mut v = SpkSlotView { ring, capacity_tokens: capacity, recurrent_bytes: g.recurrent_bytes, ..Default::default() };
                (v.kv_layers, v.ring_entries) = (g.kv_layers as u32, g.ring_entries as u32);
                for l in 0..g.kv_layers as usize {
                    (v.kv_rows[l], v.index_keys[l]) = (state(capacity * g.kv_row_bytes as u64), state(capacity * g.index_key_bytes as u64));
                }
                records.extend(v.to_bytes());
            }
            let [ctl, slot] = [&blocks, &records].map(|b| device.alloc(b.len() as u64, MemClass::Control).unwrap().dev);
            scratch.control = ControlAddrs { ctl, slot, ..Default::default() };
            let start = device.memory.iter().zip(0..).map(|(b, i)| noise(i, b.bytes)).collect();
            device.put(&start);
            device.write(ctl, &blocks).unwrap();
            device.write(slot, &records).unwrap();
            let start = device.image();
            let drafter = if k > 0 { Drafter::Draft(k) } else { Drafter::Off };
            let shape = StepShape { entries, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
            Rig { store, arch, scratch, shape, device, start }
        }

        /// Puts two buffers in one place.
        fn share(&mut self, a: &str, b: &str) {
            let larger = [a, b].map(|n| self.scratch.buffers[n]).into_iter().max_by_key(|b| b.bytes).unwrap();
            for name in [a, b] {
                self.scratch.buffers.get_mut(name).unwrap().dev = larger.dev;
            }
        }

        fn bind(&self, dual: bool) -> Box<dyn BoundArch> {
            let mut bound = self.arch.bind(self.store, &self.scratch, self.store.recipe()).unwrap();
            assert!(!dual || bound.enable_dual_stream());
            bound
        }

        /// What two steps launch, and all memory after them.
        fn run(&mut self, dual: bool) -> (Vec<String>, Image) {
            let bound = self.bind(dual);
            self.device.put(&self.start);
            for _ in 0..2 {
                bound.emit_step(self.shape, &mut self.device).unwrap();
            }
            (std::mem::take(&mut self.device.log), self.device.image())
        }

        /// The buffers in which two images differ; "" is the state or a control block.
        fn differ(&self, a: &Image, b: &Image) -> BTreeSet<&str> {
            let name = |i: usize| self.scratch.buffers.iter().find(|(_, b)| b.dev == self.device.memory[i].dev).map_or("", |(n, _)| n);
            (0..a.len()).filter(|&i| a[i] != b[i]).map(name).collect()
        }
    }

    /// Whatever order the lanes run in, a step leaves the bytes that one stream leaves: the state, the control
    /// blocks, the logits, the drafts and the scratch. Only the two buffers in which an update waits for K02 may
    /// differ: one stream has no use for `shared_y`, and leaves the last update in `upd`.
    #[test]
    fn a_step_with_forks_leaves_the_bytes_of_one_stream() {
        for (recipe, (entries, k)) in RECIPES.into_iter().flat_map(|r| [(1, 0), (1, 2), (2, 1), (3, 2)].map(|s| (r, s))) {
            let mut rig = Rig::new(recipe, entries, k);
            let (launches, one) = rig.run(false);
            assert_eq!(forks(&launches), 0);
            for turns in orders().take(8) {
                let at = format!("{}, {entries} entries, K = {k}, turns {turns:#x}", recipe.name());
                rig.device.turns = turns;
                let (launches, two) = rig.run(true);
                assert_eq!(forks(&launches), 2 * (2 + k as usize), "{at}: a fork for each block with experts and each draft of two steps");
                let other = rig.differ(&one, &two);
                assert!(other.is_subset(&["shared_y", "upd"].into()), "{at}: {other:?}");
            }
        }
    }

    /// Two buffers that one stream never has in use at the same time may be one. The lanes of a fork may
    /// not: the gate refuses each fork that uses both, and what is launched instead is what one stream
    /// launches. Without the gate, the logits depend on the order the lanes run in.
    #[test]
    fn a_fork_whose_lanes_share_a_buffer_runs_in_one_stream() {
        for recipe in RECIPES {
            // Every fork uses `shared_h`; `shared_y` only those of the trunk, not those of the two drafts.
            for (origins, left) in [("shared_h", 0), ("shared_y", 2 * 2)] {
                let at = format!("{}: `{origins}` of the origin and `moe_y` of the side lane", recipe.name());
                let mut rig = Rig::new(recipe, 1, 2);
                rig.share(origins, "moe_y");
                let (launches, one) = rig.run(false);
                for turns in orders().take(4) {
                    rig.device.turns = turns;
                    let (instead, two) = rig.run(true);
                    assert_eq!(forks(&instead), left, "{at}");
                    assert!(left > 0 || instead == launches, "{at}");
                    assert_eq!(rig.differ(&one, &two), BTreeSet::new(), "{at}");
                }
                rig.device.overlap = false;
                let mut depends = |turns| {
                    rig.device.turns = turns;
                    let two = rig.run(true).1;
                    rig.differ(&one, &two).contains("logits")
                };
                assert!(orders().any(&mut depends) && !orders().all(depends), "{at}");
            }
        }
    }

    /// Nor may a launch run beside another if the gate does not know what it touches, as of K06 and K08
    /// with fewer slots in `h` than routes.
    #[test]
    fn a_fork_with_a_launch_the_gate_does_not_know_runs_in_one_stream() {
        for recipe in RECIPES {
            let mut rig = Rig::new(recipe, 2, 1);
            // Room for one row. The reference has no such kernel either, so this is on paper.
            rig.scratch.buffers.get_mut("moe_h").unwrap().bytes /= 9;
            rig.device.inner.begin_graph().unwrap();
            let (launches, _) = rig.run(false);
            assert!(rig.run(true).0 == launches && forks(&launches) == 0, "{}", recipe.name());
        }
    }

    /// The gate is asked about a fork once for each shape of a pass, so a step like one before it costs the host
    /// nothing. What it says goes for that shape alone: here `shared_y` begins two rows into `lat_up`, and the
    /// trunk forks in passes of one row and of two, but not of three.
    #[test]
    fn the_gate_is_asked_once_for_each_shape_of_a_pass() {
        for recipe in RECIPES {
            let mut rig = Rig::new(recipe, 3, 2);
            let two_rows = bf16_rows(2, rig.arch.dims.d_model);
            rig.scratch.buffers.get_mut("shared_y").unwrap().dev = rig.scratch.buffers["lat_up"].dev + two_rows;
            let mut bound = rig.bind(true);
            // On paper: the control blocks are those of a step of three entries.
            rig.device.inner.begin_graph().unwrap();
            // How often the gate is asked in a step, and the forks there are.
            let mut step = |bound: &dyn BoundArch, entries: u8, k: u8| {
                let drafter = if k > 0 { Drafter::Draft(k) } else { Drafter::Off };
                bound.emit_step(StepShape { entries, k, drafter, ..rig.shape }, &mut rig.device).unwrap();
                (rig.device.asked.take(), forks(&std::mem::take(&mut rig.device.log)))
            };
            // Two blocks have experts. The first draft is the same after every pass of as many entries.
            let shapes = [((1, 0), 2, 2), ((1, 1), 2 + 1, 2 + 1), ((1, 2), 2 + 1, 2), ((3, 0), 2, 0), ((2, 0), 2, 2), ((2, 1), 2 + 1, 1)];
            for ((entries, k), asked, forks) in shapes {
                assert_eq!(step(bound.as_ref(), entries, k), (asked, forks), "{}, {entries} entries, K = {k}", recipe.name());
            }
            for ((entries, k), _, forks) in shapes {
                assert_eq!(step(bound.as_ref(), entries, k), (0, forks), "{}, {entries} entries, K = {k}, again", recipe.name());
            }
            // Where the scales of the experts lie may be another place now.
            bound.pack_scales(&mut ReferenceBackend::new()).unwrap();
            assert_eq!(step(bound.as_ref(), 1, 0), (2, 2), "{}", recipe.name());
        }
    }

    /// What the gate goes by ([`touches`]) is what the reference kernels do.
    #[test]
    fn no_launch_reads_or_writes_more_than_the_gate_knows() {
        for (recipe, experts) in RECIPES.into_iter().zip(["K06", "K08"]) {
            for (entries, k) in [(1, 2), (2, 1)] {
                let mut rig = Rig::new(recipe, entries, k);
                rig.device.hold = Some(BTreeSet::new());
                rig.run(true);
                rig.run(false);
                let held = rig.device.hold.unwrap();
                assert!(held.is_superset(&["K02", "K03", "K05", experts, "K09", "K11", "K12"].into()), "{held:?}");
            }
        }
    }

    /// `params.json` of the reference checkpoint, reduced to what the converter and the program read.
    const REFERENCE_MODEL: &str = r#"{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,"vocab_size":262144,
        "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "dsa":{"n_heads":4,"head_dim":128,"topk":2048},
        "moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768,"routed_scale":3.16},
        "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"num_householder":3},"mtp":{"n_layers":1}}"#;

    /// What a conversion of it writes, without the bytes: each tensor has addresses of its own.
    struct Planned {
        recipe: RecipeId,
        tensors: Vec<TensorDesc>,
        /// What the host reads of the small ones.
        zeros: Vec<u8>,
    }

    impl Planned {
        fn new(recipe: RecipeId) -> Planned {
            let mut end = 0;
            let place = |p: inventory::Planned| {
                end += p.bytes;
                let (offset, stride_bytes) = (end - p.bytes, p.stride);
                let d = desc(&p.name, p.role as u16, p.layer, p.format as u16, &p.shape, p.bytes);
                TensorDesc { offset, group: p.group, tile_rows: p.tile_rows, stride_bytes, sub_offsets: p.sub_offsets, aux: p.aux, ..d }
            };
            let dims = Dims::from_params(REFERENCE_MODEL.as_bytes()).unwrap();
            let tensors = inventory::tensors(&dims, recipe, Some(44_800), None).unwrap().into_iter().map(place).collect();
            Planned { recipe, tensors, zeros: vec![0; 8192] }
        }
    }

    impl WeightStore for Planned {
        fn arch_id(&self) -> ArchId {
            ArchId::NEMOCHONK_NANO
        }
        fn recipe(&self) -> RecipeId {
            self.recipe
        }
        fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
            let role = role as u16;
            let desc = self.tensors.iter().find(|t| (t.role, t.layer) == (role, layer.unwrap_or(LAYER_GLOBAL))).ok_or(WeightError::Missing { role, layer })?;
            let host = self.zeros.get(..desc.bytes as usize).unwrap_or(&[]);
            Ok(TensorView { desc, host, device_addr: self.payload_region().addr + desc.offset })
        }
        fn tensors(&self) -> &[TensorDesc] {
            &self.tensors
        }
        fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
            (kind == MetaKind::Params).then_some(REFERENCE_MODEL.as_bytes())
        }
        fn residency(&self) -> Residency {
            Residency::Device
        }
        fn total_bytes(&self) -> u64 {
            self.tensors.iter().map(|t| t.bytes).sum()
        }
        fn payload_region(&self) -> HostRegion {
            HostRegion { addr: 1 << 60, bytes: self.total_bytes() }
        }
    }

    /// The gate lets every fork of the reference model run: 28 blocks with experts, and one for each draft. Its
    /// buffers lie side by side here, without a byte between them. A prefill pass has no fork.
    #[test]
    fn the_gate_refuses_no_fork_of_the_reference_model() {
        for recipe in RECIPES {
            let store = Planned::new(recipe);
            let arch = arch_from_store(&store, &RouterConfig::default()).unwrap();
            // As the server runs it.
            let limits =
                Limits { max_prefill_rows: 8192, max_step_rows: 3, max_step_entries: SPK_MAX_ENTRIES, max_program_rows: SPK_STEP_ROWS, max_context: 131_072 };
            let (mut end, mut places) = (1 << 61, vec![store.payload_region()]);
            let mut place = |bytes: u64| {
                places.push(HostRegion { addr: end, bytes });
                end += bytes;
                end - bytes
            };
            let [ctl, slot] = [SpkStepCtl::BYTES, SpkSlotView::BYTES].map(|b| place(SPK_MAX_ENTRIES as u64 * b as u64));
            let plan = arch.scratch_plan(&limits).buffers.into_iter();
            let buffers = plan.map(|(name, bytes)| (name, Buf { dev: place(bytes), bytes, class: MemClass::Scratch })).collect();
            let scratch = ScratchMap { buffers, control: ControlAddrs { ctl, slot, ..Default::default() } };
            let mut bound = arch.bind(&store, &scratch, recipe).unwrap();
            assert!(bound.enable_dual_stream());
            for (entries, k) in (1..=SPK_MAX_ENTRIES).flat_map(|e| (0..=2).map(move |k| (e, k))).filter(|(e, k)| e * (1 + k) <= SPK_STEP_ROWS) {
                let drafter = if k > 0 { Drafter::Draft(k as u8) } else { Drafter::Off };
                let mut device = TwoStreams::on_paper(&places);
                let shape = StepShape { entries: entries as u8, k: k as u8, head: HeadMode::Full, part: StepPart::Whole, drafter };
                bound.emit_step(shape, &mut device).unwrap();
                assert_eq!(forks(&device.log), 28 + k as usize, "{}, {entries} entries, K = {k}", recipe.name());
            }
            let mut device = TwoStreams::on_paper(&places);
            bound.emit_prefill(PrefillRows { start: 0, len: 64, checkpoints: GridBitmap::default(), ring_in: 0, ring_out: 1, mtp: true }, &mut device).unwrap();
            assert_eq!(forks(&device.log), 0);
        }
    }
}

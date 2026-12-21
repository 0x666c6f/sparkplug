//! `HybridArch`: the GDP / DSA / latent-MoE hybrid as a program over K01–K14
//! (ARCHITECTURE.md §3.2, CUDA_KERNELS.md §4).
//!
//! One implementation serves NemoChonk-Nano and the tiny fixture: the block structure is read from
//! the artifact's tensor inventory (which roles exist for which layer) and the dimensions from its
//! `params.json`, so both architectures run the same program.
use std::sync::Arc;

use serde_json::Value;
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, sigmoid};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};

/// The largest context any hybrid model is served at in M0.
pub const MAX_CONTEXT_CAP: u32 = 524_288;
/// Ring entries per slot: the state before a step, after it, and room for K = 2 drafts.
pub const RING_ENTRIES: u8 = 4;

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
}

impl HybridArch {
    /// Reads the block structure from the store's inventory and the dimensions from its params.
    pub fn from_store(store: &dyn WeightStore, routing: Routing) -> Result<HybridArch, ArchError> {
        let params = store.metadata(MetaKind::Params).ok_or_else(|| ArchError::MissingTensor("params.json metadata".into()))?;
        let dims = HybridDims::from_params(params)?;
        let has = |role: TensorRole, layer: u16| store.tensor(role, Some(layer)).is_ok();
        let (mut blocks, mut gdp, mut dsa) = (vec![], 0, 0);
        for index in 0..LAYER_GLOBAL {
            if !has(TensorRole::ResidMixerNorm, index) {
                break;
            }
            let mixer = if has(TensorRole::GdpWqkvGate, index) {
                gdp += 1;
                MixerKind::Gdp { ordinal: gdp - 1 }
            } else if has(TensorRole::DsaQkv, index) {
                dsa += 1;
                MixerKind::Dsa { kv_layer: dsa - 1 }
            } else {
                return Err(ArchError::MissingTensor(format!("block {index} has neither a GDP nor a DSA mixer")));
            };
            let ffn = if has(TensorRole::MlpW1, index) {
                FfnKind::Dense
            } else if has(TensorRole::MoeGate, index) {
                FfnKind::Moe
            } else {
                FfnKind::None
            };
            blocks.push(BlockPlan { index, mixer, ffn });
        }
        if blocks.is_empty() {
            return Err(ArchError::MissingTensor("no blocks in the artifact".into()));
        }
        if dsa > 16 {
            return Err(ArchError::Unsupported(format!("{dsa} DSA layers (at most 16)")));
        }
        let id = store.arch_id();
        let spec = ArchSpec {
            name: id.name(),
            vocab_size: dims.vocab,
            d_model: dims.d_model,
            n_blocks: blocks.len() as u16,
            max_context: dims.max_context,
            max_k: 0,
            bos: 1,
            eos: 2,
            dialect: ChatDialect::MistralV15,
        };
        Ok(HybridArch { id, spec, dims, blocks, routing })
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
}

/// Rows of the indexer-score scratch (`idx_scores`).
const SCORE_ROWS: u32 = 256;
/// Rows the attention scratch (`attn_parts`) lets K12 split over one block per 32 selected
/// positions: the rows of a decode step. A pass of more rows gets fewer blocks per row.
const PART_ROWS: u32 = 4;
const BF16: u64 = 2;
const F32: u64 = 4;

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
                    out.push(req(R::DsaQkv, l, Mxfp8T16, &[(d.attn_heads + 2) * d.head_dim, d.d_model]));
                    out.push(req(R::DsaOproj, l, Mxfp8T16, &[d.d_model, d.attn_heads * d.head_dim]));
                    out.push(req(R::DsaIdxWq, l, Mxfp8T16, &[d.idx_heads * d.idx_dim, d.d_model]));
                    out.push(req(R::DsaIdxWkWp, l, RawBf16, &[d.idx_dim + d.idx_heads, d.d_model]));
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
                    out.push(req(R::MoeGate, l, RawBf16, &[d.experts, d.d_model]));
                    out.push(req(R::MoeRouterBias, l, RawF32, &[d.experts]));
                    out.push(req(R::MoeLatentDown, l, Mxfp8T16, &[d.expert_latent, d.d_model]));
                    out.push(req(R::MoeLatentNorm, l, RawBf16, &[d.expert_latent]));
                    out.push(req(R::MoeLatentUp, l, Mxfp8T16, &[d.d_model, d.expert_latent]));
                    out.push(req(R::MoeSharedW1, l, Int4G32T16, &[d.expert_hidden, d.d_model]));
                    out.push(req(R::MoeSharedW2, l, Int4G32T16, &[d.d_model, d.expert_hidden]));
                    out.push(req(R::MoeExperts, l, expert_format, &[d.experts, d.expert_hidden, d.expert_latent]));
                }
            }
        }
        out
    }

    fn state_geometry(&self) -> StateGeometry {
        StateGeometry {
            kv_layers: self.n_dsa() as u16,
            kv_row_bytes: kv_row_bytes(self.dims.head_dim),
            index_key_bytes: index_key_bytes(self.dims.idx_dim),
            recurrent_bytes: self.n_gdp() as u64 * self.dims.gdp.state_bytes(),
            checkpoint_grid: 64,
            ring_entries: RING_ENTRIES,
        }
    }

    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
        let d = &self.dims;
        let m = limits.max_prefill_rows.max(limits.max_step_rows).max(1) as u64;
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
        if self.n_dsa() > 0 {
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
            add("attn_parts", smqa_parts_floats(PART_ROWS, d.idx_topk.div_ceil(32), d.attn_heads, d.head_dim) * F32);
        }
        if self.has_ffn(FfnKind::Dense) {
            add("mlp_h", m * d.hidden as u64 * BF16);
        }
        if self.has_ffn(FfnKind::Moe) {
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
        let step_rows = limits.max_step_rows.max(1) as u64;
        add("logits", step_rows * d.vocab as u64 * F32);
        add("sampled", 8 * 4);
        ScratchPlan { buffers: b }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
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
                    let experts = w(TensorRole::MoeExperts, l)?;
                    let w25 = experts.format == TensorFormat::W25Q2 as u32;
                    FfnW::Moe(Box::new(MoeW {
                        shortcut_norm: addr(TensorRole::MoeShortcut, l)?,
                        shortcut_read: read_gains(&shortcut[d..]),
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
                        prune: self.routing.prunes(b.index),
                        min_k: self.routing.min_k,
                        cum_mass: self.routing.cum_mass,
                    }))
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
            moe_y: opt("moe_y"),
            lat_out: opt("lat_out"),
            lat_up: opt("lat_up"),
            shared_h: opt("shared_h"),
            logits: s("logits")?,
            sampled: s("sampled")?,
        };
        Ok(Box::new(BoundHybrid {
            dims: self.dims.clone(),
            ring_entries: RING_ENTRIES as u32,
            embed: w(TensorRole::EmbedTok, None)?,
            head: w(TensorRole::HeadInt4, None)?,
            final_norm: addr(TensorRole::FinalNorm, None)?,
            readout: read_gains(&final_norm[d..]),
            blocks,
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
    moe_y: Dev,
    lat_out: Dev,
    lat_up: Dev,
    shared_h: Dev,
    logits: Dev,
    sampled: Dev,
}

struct BoundHybrid {
    dims: HybridDims,
    ring_entries: u32,
    embed: SpkWeight,
    head: SpkWeight,
    final_norm: Dev,
    readout: [f32; 3],
    blocks: Vec<BoundBlock>,
    bufs: Bufs,
    control: ControlAddrs,
}

/// The epilogue of a K03/K04 launch.
#[derive(Clone, Copy)]
enum Epi {
    None,
    ClampedRelu2,
    Add(Dev),
    Wht64Half(u64),
    Half,
}

/// How one trunk pass is run: a prefill window or a decode step.
#[derive(Clone, Copy)]
enum Pass {
    Prefill(PrefillRows),
    Step,
}

impl Pass {
    fn rows(self) -> u32 {
        match self {
            Pass::Prefill(p) => p.len,
            Pass::Step => 1,
        }
    }
    /// The control block for kernels that may read it: prefill kernels run without one.
    fn ctl(self, c: &ControlAddrs) -> Dev {
        match self {
            Pass::Prefill(_) => 0,
            Pass::Step => c.ctl,
        }
    }
}

impl BoundHybrid {
    fn linear(&self, sink: &mut dyn Backend, pass: Pass, w: SpkWeight, x: Dev, y: Dev, epi: Epi) -> Result<(), ArchError> {
        let (epilogue, add, mask) = match epi {
            Epi::None => (SPK_EPI_NONE, 0, 0),
            Epi::ClampedRelu2 => (SPK_EPI_CLAMPED_RELU2_BF16, 0, 0),
            Epi::Add(add) => (SPK_EPI_ADD_BF16, add, 0),
            Epi::Wht64Half(mask) => (SPK_EPI_WHT64_HALF, 0, mask),
            Epi::Half => (SPK_EPI_HALF, 0, 0),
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
            Pass::Step => KernelCall::LinearDecode(&a),
        };
        sink.launch(&call)?;
        Ok(())
    }

    /// K02 with an optional pending write, a read into `out_a`, and an optional second read.
    fn resid(
        &self,
        sink: &mut dyn Backend,
        rows: u32,
        write: Option<Gains>,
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
        if let Some(g) = write {
            a.ops |= SPK_RN_WRITE;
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

    /// The trunk over `pass.rows()` rows, ending with the final readout in `fin`.
    fn trunk(&self, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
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
        };
        sink.launch(&KernelCall::EmbedGather(&embed))?;
        let mut pending: Option<Gains> = None;
        for blk in &self.blocks {
            let shortcut = match &blk.ffn {
                FfnW::Moe(m) => Some((m.shortcut_read, m.shortcut_norm, b.xb)),
                _ => None,
            };
            self.resid(sink, rows, pending.take(), (blk.mixer_gains.read, blk.mixer_norm, b.xa), shortcut)?;
            self.mixer(blk, pass, sink)?;
            pending = Some(blk.mixer_gains);
            let Some((norm, g)) = blk.ffn_rn else { continue };
            self.resid(sink, rows, pending.take(), (g.read, norm, b.xa), None)?;
            match &blk.ffn {
                FfnW::None => unreachable!("an FFN read without an FFN"),
                FfnW::Dense { w1, w2 } => {
                    self.linear(sink, pass, *w1, b.xa, b.mlp_h, Epi::ClampedRelu2)?;
                    self.linear(sink, pass, *w2, b.mlp_h, b.upd, Epi::None)?;
                }
                FfnW::Moe(m) => self.moe(m, pass, sink)?,
            }
            pending = Some(g);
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
                    Pass::Prefill(p) => {
                        let a = SpkGdpPrefillArgs {
                            u: b.gdp_u,
                            x: b.xa,
                            out: b.gdp_o,
                            records: b.gdp_rec,
                            decay_beta: *decay_beta,
                            conv: *conv,
                            decay_params: *decay_params,
                            o_norm_weight: *o_norm,
                            slot: c.slot,
                            ring_offset: *ring_offset,
                            ring_in: p.ring_in,
                            ring_out: p.ring_out,
                            checkpoint_bitmap: c.checkpoint_bitmap,
                            checkpoint_out: c.checkpoint_out,
                            start_position: p.start,
                            rows,
                            heads: g.heads,
                            key_dim: g.key_dim,
                            value_dim: g.value_dim,
                            householder: g.householder,
                            d_model: dm.d_model,
                        };
                        sink.launch(&KernelCall::GdpPrefill(&a))?;
                    }
                    Pass::Step => {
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
                            flags: 0,
                            d_model: dm.d_model,
                            reserved: 0,
                            records: b.gdp_rec,
                        };
                        sink.launch(&KernelCall::GdpDecode(&a))?;
                    }
                }
                self.linear(sink, pass, *o_proj, b.gdp_o, b.upd, Epi::None)
            }
            MixerW::Dsa { kv_layer, qkv, o_proj, wq_b, wk_wp, q_norm, k_norm } => {
                self.linear(sink, pass, *qkv, b.xa, b.qkv, Epi::None)?;
                let (start, from_ctl) = match pass {
                    Pass::Prefill(p) => (p.start, 0),
                    Pass::Step => (0, 1),
                };
                let mut idx = SpkDsaIndexArgs {
                    qkv: b.qkv,
                    x: b.xa,
                    q_idx: b.q_idx,
                    wk_wp: *wk_wp,
                    q_norm: *q_norm,
                    k_norm: *k_norm,
                    head_w: b.head_w,
                    x_ln: b.x_ln,
                    sel: b.sel,
                    ctl: pass.ctl(c),
                    slot: c.slot,
                    start_position: start,
                    ops: SPK_DSA_APPEND,
                    rows,
                    kv_layer: *kv_layer,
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
                };
                sink.launch(&KernelCall::DsaIndex(&idx))?;
                self.linear(sink, pass, *wq_b, b.x_ln, b.q_idx, Epi::None)?;
                idx.ops = SPK_DSA_TOPK;
                sink.launch(&KernelCall::DsaIndex(&idx))?;
                let att = SpkSmqaArgs {
                    qkv: b.qkv,
                    sel: b.sel,
                    out: b.attn,
                    ctl: pass.ctl(c),
                    slot: c.slot,
                    rows,
                    kv_layer: *kv_layer,
                    heads: dm.attn_heads,
                    head_dim: dm.head_dim,
                    topk: dm.idx_topk,
                    row_sel: SPK_ROWS_ALL,
                    parts: b.attn_parts,
                    parts_floats: b.attn_parts_floats,
                    reserved: 0,
                };
                sink.launch(&KernelCall::SmqaAttend(&att))?;
                self.linear(sink, pass, *o_proj, b.attn, b.upd, Epi::None)
            }
        }
    }

    /// Routed experts on the shortcut read `xb`, shared experts on the FFN read `xa`; their sum is
    /// the block's update.
    fn moe(&self, m: &MoeW, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, dm) = (&self.bufs, &self.dims);
        let rows = pass.rows();
        let router = SpkRouterArgs {
            gate: m.gate,
            bias: m.bias,
            x: b.xb,
            logits_in: 0,
            logits: b.router_logits,
            ids: b.route_ids,
            weights: b.route_w,
            groups: b.groups,
            ctl: pass.ctl(&self.control),
            routed_scale: dm.routed_scale,
            cum_mass: m.cum_mass,
            top_k: dm.top_k,
            min_k: m.min_k,
            prune: m.prune as u32,
            rows,
            row_sel: SPK_ROWS_ALL,
            group_width: 16,
        };
        sink.launch(&KernelCall::RouterTopk(&router))?;
        // W25 experts take the latent rotated (WHT64 with the file's sign mask); MXFP4 plain FP16.
        let epi = if m.w25 { Epi::Wht64Half(m.sign_mask) } else { Epi::Half };
        self.linear(sink, pass, m.latent_down, b.xb, b.lat_a, epi)?;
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
            chunk_rows: rows,
            flags: 0,
            top_k: dm.top_k,
        };
        let call = match (m.w25, pass) {
            (false, _) => KernelCall::Mxfp4Moe(&e),
            (true, Pass::Prefill(_)) => KernelCall::W25Prefill(&e),
            (true, Pass::Step) => KernelCall::W25Decode(&e),
        };
        sink.launch(&call)?;
        self.linear(sink, pass, m.latent_up, b.lat_out, b.lat_up, Epi::None)?;
        self.linear(sink, pass, m.shared_w1, b.xa, b.shared_h, Epi::ClampedRelu2)?;
        self.linear(sink, pass, m.shared_w2, b.shared_h, b.upd, Epi::Add(b.lat_up))
    }

    /// K13 over one row of `fin`, full INT4 head, into `logits`.
    fn head(&self, sink: &mut dyn Backend, row: u32, ctl: Dev) -> Result<(), ArchError> {
        let b = &self.bufs;
        let a = SpkHeadArgs {
            head: self.head,
            x: b.fin + row as u64 * self.dims.d_model as u64 * BF16,
            logits: b.logits,
            ctl,
            ops: SPK_HEAD_FULL,
            rows: 1,
            row_sel: SPK_ROWS_ALL,
            ..Default::default()
        };
        sink.launch(&KernelCall::HeadScreen(&a))?;
        Ok(())
    }

    fn sample(&self, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let a = SpkSampleArgs {
            ctl: self.control.ctl,
            cand_ids: 0,
            cand_logits: 0,
            logits: self.bufs.logits,
            sampled: self.bufs.sampled,
            ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
            rows: 1,
            cap: 0,
            vocab: self.dims.vocab,
            ring_entries: self.ring_entries,
            reserved: 0,
        };
        sink.launch(&KernelCall::SampleVerify(&a))?;
        Ok(())
    }
}

impl BoundArch for BoundHybrid {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows.len == 0 {
            return Err(ArchError::Unsupported("empty prefill pass".into()));
        }
        self.trunk(Pass::Prefill(rows), sink)?;
        if rows.want_logits {
            self.head(sink, rows.len - 1, 0)?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if shape.k != 0 {
            return Err(ArchError::Unsupported(format!("K = {} (M0 runs K = 0)", shape.k)));
        }
        if shape.head != HeadMode::Full || shape.part == StepPart::DraftOnly {
            return Err(ArchError::Unsupported("M0 steps use the full head and no drafter".into()));
        }
        self.trunk(Pass::Step, sink)?;
        self.head(sink, 0, self.control.ctl)?;
        if shape.part == StepPart::Whole {
            self.sample(sink)?;
        }
        Ok(())
    }

    fn emit_sample(&self, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.sample(sink)
    }

    fn outputs(&self) -> ProgramOutputs {
        ProgramOutputs { logits: self.bufs.logits, sampled: self.bufs.sampled }
    }
}

/// The architecture an artifact declares, with the routing the engine configures.
pub fn arch_from_store(store: &dyn WeightStore, router: &RouterConfig) -> Result<Arc<HybridArch>, ArchError> {
    let routing = match store.arch_id() {
        ArchId::NEMOCHONK_NANO => Routing::from_config(router),
        ArchId::TINY_FIXTURE => Routing::unpruned(),
        other => return Err(ArchError::Unsupported(format!("architecture id {:#x}", other.0))),
    };
    Ok(Arc::new(HybridArch::from_store(store, routing)?))
}

/// The ids of the special tokens every hybrid model shares.
pub const BOS: TokenId = 1;
pub const EOS: TokenId = 2;

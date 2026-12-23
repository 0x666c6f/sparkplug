//! `DenseArch`: a dense grouped-query-attention transformer of the Llama-3 / Mistral-dense family —
//! RMSNorm, RoPE, GQA, SwiGLU MLP, no routed experts — as a program over K01–K03, K13, K14 and the
//! dense attention families K15 and K16 (ADR-011's `dense` runtime profile).
//!
//! Each block is
//!
//! ```text
//! xn = rms_norm(x) · attn_norm                        K02 (plain)
//! qkv = W_qkv · xn                                    K03 / K04
//! rotate q and k (RoPE, rotate-half); K, V → arena    K15
//! a = softmax(q·Kᵀ / √head_dim) · V   (GQA, causal)   K16
//! x = W_o · a + x                                     K03 / K04, residual epilogue
//! xn = rms_norm(x) · ffn_norm                         K02 (plain)
//! g = W1 · xn                                         K03 / K04
//! h = silu(g) ⊙ (W3 · xn)                             K03 / K04, SwiGLU epilogue
//! x = W2 · h + x                                      K03 / K04, residual epilogue
//! ```
//!
//! then the final norm, the INT4 head (with the Q2 screen when the artifact has it) and K14. No
//! router, no route grouping, no expert gather: the program never launches K05–K08.
//!
//! Muse-Glimmer is the same stack with a block of its own ([`muse`]): normalised queries and keys, a
//! gate on the attention's output, a norm after each sublayer too, sliding windows and layers
//! without positions, and a softcap on the logits. Its matrices may be the 4-bit codes of Meta's own
//! release (recipe `packed-int4`, docs/MUSE_W7.md), and then the artifact may have Meta's DFlash-2
//! drafter too ([`crate::dflash`]).
//!
//! **State.** One KV arena per slot (`kv_layers = 1`) whose position-major rows pack every layer's
//! K and V in BF16 ([`gqa_kv_row_bytes`]), and the drafter's behind them, so a model may have any number
//! of layers; no indexer keys, no recurrent state. A prefix therefore resumes at any position, and rolling
//! back is moving `context_len`. Muse-Glimmer can have a ring for the layers with a window ([`kv`]).
//!
//! **Windows.** The engine runs this architecture at K = 0, unless the artifact has a drafter: then at up
//! to K = 7. Speculation windows of up to 16 rows — chains and draft trees, ADR-011's K = 6…12 — are run
//! through [`BoundDense::emit_window`] and committed with [`BoundDense::emit_kv_moves`].
use std::sync::Arc;

use serde_json::Value;
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::{SpkRowsAt, V3Call, V3Op};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};

use crate::dflash::{self, BoundDflash, DflashDims};
use crate::hybrid::{spk_weight, SCREEN_CAP, SCREEN_MIN_RANK};
use crate::rope::RopeParams;
use crate::{check_layouts, check_tensors, context, fits, scale};

mod kv;
mod muse;

use kv::Place;
pub use muse::MuseBlock;

/// The largest context the engine serves.
pub const MAX_CONTEXT_CAP: u32 = 524_288;
/// The slots a step program advances: K15 and K16 find one slot, by the control block and the slot
/// record they are given.
const MAX_STEP_ENTRIES: u32 = 1;
const BF16: u64 = 2;
const F32: u64 = 4;

/// Dimensions of a dense GQA model, from the artifact's canonical `params.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseDims {
    pub d_model: u32,
    pub vocab: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub hidden: u32,
    pub eps: f32,
    pub max_context: u32,
    pub rope: RopeParams,
    /// Muse-Glimmer's block; `None` is the Llama block.
    pub block: Option<MuseBlock>,
    /// The drafter that the artifact has beside Muse-Glimmer.
    pub drafter: Option<DflashDims>,
    /// Rows of the ring that a slot has for the K and V of the layers with a window
    /// ([`DenseArch::with_kv_ring`]). 0: every layer's stand in its arena.
    pub kv_ring: u32,
    pub bos: TokenId,
    /// The tokens that end a generation. The engine stops at the first ([`ArchSpec::eos`]); a
    /// request stops at the others when they are among its stop tokens.
    pub eos: Vec<TokenId>,
}

/// The canonical parameters this runtime reads (WEIGHT_FORMAT.md §5.1).
const PARAMS: [&str; 18] = [
    "sparkplug_arch",
    "dim",
    "n_layers",
    "head_dim",
    "hidden_dim",
    "n_heads",
    "n_kv_heads",
    "norm_eps",
    "vocab_size",
    "rope_theta",
    "rope_scaling",
    "rope_layout",
    "max_position_embeddings",
    "tied_embeddings",
    "block",
    "drafter",
    "bos_token_id",
    "eos_token_ids",
];

impl DenseDims {
    pub fn from_params(json: &[u8]) -> Result<DenseDims, ArchError> {
        let v: Value = serde_json::from_slice(json).map_err(|e| ArchError::BadShape(format!("params.json: {e}")))?;
        let int = |k: &str| -> Result<u32, ArchError> {
            v[k].as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ArchError::BadShape(format!("params.json: missing integer {k}")))
        };
        // A parameter of a later format is a part of the model this program would leave out.
        if let Some(k) = v.as_object().into_iter().flat_map(|m| m.keys()).find(|k| !PARAMS.contains(&k.as_str())) {
            return Err(ArchError::Unsupported(format!("params.json: `{k}` is not known to this runtime")));
        }
        let layers = int("n_layers")?;
        let token = |x: &Value| -> Result<TokenId, ArchError> {
            x.as_u64().and_then(|t| u32::try_from(t).ok()).ok_or_else(|| ArchError::BadShape(format!("params.json: {x} is not a token id")))
        };
        let mut d = DenseDims {
            d_model: int("dim")?,
            vocab: int("vocab_size")?,
            layers,
            q_heads: int("n_heads")?,
            kv_heads: int("n_kv_heads")?,
            head_dim: int("head_dim")?,
            hidden: int("hidden_dim")?,
            eps: scale(&v["norm_eps"], "norm_eps", 1e-5)?,
            max_context: context(&v, MAX_CONTEXT_CAP)?,
            rope: RopeParams::from_params(&v)?,
            block: if v["block"].is_null() { None } else { Some(MuseBlock::from_params(&v["block"], layers)?) },
            drafter: None,
            kv_ring: 0,
            bos: if v["bos_token_id"].is_null() { BOS } else { token(&v["bos_token_id"])? },
            eos: match &v["eos_token_ids"] {
                Value::Null => vec![EOS],
                Value::Array(ids) => ids.iter().map(token).collect::<Result<_, _>>()?,
                x => return Err(ArchError::BadShape(format!("params.json: eos_token_ids is {x}, expected a list of token ids"))),
            },
        };
        if d.d_model == 0 || d.hidden == 0 {
            return Err(ArchError::BadShape(format!("params.json: dim is {} and hidden_dim {}", d.d_model, d.hidden)));
        }
        // A tensor names its layer in 16 bits, and one value of them is that of a tensor without a layer.
        if d.layers == 0 || d.layers > LAYER_GLOBAL as u32 || d.q_heads == 0 || d.kv_heads == 0 || d.q_heads % d.kv_heads != 0 {
            return Err(ArchError::BadShape(format!("{} q heads over {} KV heads in {} layers", d.q_heads, d.kv_heads, d.layers)));
        }
        if d.head_dim == 0 || d.head_dim % 2 != 0 {
            return Err(ArchError::BadShape(format!("head_dim {} is not even", d.head_dim)));
        }
        fits("dim", &[d.d_model])?;
        fits("n_heads and head_dim", &[d.q_heads, d.head_dim])?;
        fits("n_layers, n_kv_heads and head_dim", &[d.layers, d.kv_heads, d.head_dim])?;
        if d.eos.is_empty() || d.eos.iter().chain([&d.bos]).any(|&t| t >= d.vocab) {
            return Err(ArchError::BadShape(format!("special tokens {} and {:?} in a vocabulary of {}", d.bos, d.eos, d.vocab)));
        }
        if !v["drafter"].is_null() {
            if d.block.is_none() {
                return Err(ArchError::Unsupported("params.json: a drafter beside a model without Muse-Glimmer's block".into()));
            }
            d.drafter = Some(DflashDims::from_params(&v["drafter"], d.model())?);
        }
        Ok(d)
    }

    fn model(&self) -> dflash::Model {
        dflash::Model { d_model: self.d_model, vocab: self.vocab, layers: self.layers, kv_heads: self.kv_heads, head_dim: self.head_dim }
    }

    /// Rows of the fused QKV projection: the q heads, then the k heads, then the v heads. (Then
    /// [`DenseDims::gate_rows`].)
    pub fn qkv_rows(&self) -> u32 {
        (self.q_heads + 2 * self.kv_heads) * self.head_dim
    }
}

/// The dense GQA architecture.
#[derive(Debug, Clone)]
pub struct DenseArch {
    id: ArchId,
    spec: ArchSpec,
    pub dims: DenseDims,
    /// The artifact carries the Q2 screen of the LM head.
    pub screen: bool,
    /// Its matrices are the codes of Meta's INT4 release.
    packed: bool,
}

impl DenseArch {
    /// The architecture of a dense GQA artifact (`DENSE_GQA` or `TINY_DENSE`) that has every tensor
    /// it needs.
    pub fn from_store(store: &dyn WeightStore) -> Result<DenseArch, ArchError> {
        let id = store.arch_id();
        if !id.is_dense() {
            return Err(ArchError::Unsupported(format!("not a dense GQA artifact ({})", id.name())));
        }
        let params = store.metadata(MetaKind::Params).ok_or_else(|| ArchError::MissingTensor("params.json metadata".into()))?;
        let dims = DenseDims::from_params(params)?;
        // The table the kernels rotate by is the one the parameters describe. (With device residency
        // the host has no bytes to compare.)
        if let Ok(t) = store.tensor(TensorRole::RopeInvFreq, None) {
            if !t.host.is_empty() {
                dims.check_rope_table(&f32_slice(t.host))?;
            }
        }
        let packed = store.recipe() == RecipeId::PACKED_INT4;
        if packed && dims.block.is_none() {
            return Err(ArchError::Unsupported(format!("recipe {} for a model without Muse-Glimmer's block", store.recipe().name())));
        }
        if !packed && dims.drafter.is_some() {
            return Err(ArchError::Unsupported(format!("a drafter in an artifact of recipe {}", store.recipe().name())));
        }
        // Left out by choice as a whole; half a screen is an error.
        let screen = [TensorRole::HeadQ2Codes, TensorRole::HeadQ2Params].into_iter().any(|r| store.tensor(r, None).is_ok());
        let arch = DenseArch::new(id, dims, screen, packed);
        check_tensors(&arch, store)?;
        Ok(arch)
    }

    fn new(id: ArchId, dims: DenseDims, screen: bool, packed: bool) -> DenseArch {
        let max_k = dims.drafter.as_ref().map_or(0, DflashDims::max_drafts);
        let spec = ArchSpec {
            name: id.name(),
            vocab_size: dims.vocab,
            d_model: dims.d_model,
            n_blocks: dims.layers as u16,
            max_context: dims.max_context,
            // Without a drafter the engine decodes exactly (ADR-012 E-D1). Windows are `emit_window`'s.
            max_k,
            // Nor are there host drafts then: the engine's host windows (`HostDrafter`) are the hybrid's.
            max_window_k: max_k,
            bos: dims.bos,
            eos: dims.eos[0],
            // Muse-Glimmer's chat format is no `ChatDialect`: `serve` renders it by the artifact's own format
            // (`sparkplug_format::chat`), and `run` and `bench` render no chat format.
            dialect: if dims.block.is_some() { ChatDialect::Raw } else { ChatDialect::MistralV15 },
        };
        DenseArch { id, spec, dims, screen, packed }
    }

    /// [`ModelArch::bind`] without the box: the windows of [`BoundDense`] are not part of the
    /// engine's interface.
    pub fn bind_dense(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<BoundDense, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
        }
        check_tensors(self, weights)?;
        check_layouts(self, weights)?;
        let d = &self.dims;
        let get = |role: TensorRole, layer: Option<u16>| -> Result<TensorView<'_>, ArchError> {
            weights.tensor(role, layer).map_err(|e| ArchError::MissingTensor(format!("{role:?} layer {layer:?}: {e}")))
        };
        let w = |role, layer| get(role, layer).map(|v| spk_weight(&v));
        let addr = |role, layer| get(role, layer).map(|v| v.device_addr);
        let mut layers = vec![];
        for l in 0..d.layers as u16 {
            let l = Some(l);
            let qkv = w(TensorRole::AttnQkv, l)?;
            layers.push(LayerW {
                attn_norm: addr(TensorRole::ResidMixerNorm, l)?,
                qkv: tile_rows(qkv, 0, d.qkv_rows())?,
                attn_gate: match d.gate_rows() {
                    0 => None,
                    n => Some(tile_rows(qkv, d.qkv_rows(), n)?),
                },
                o_proj: w(TensorRole::AttnOproj, l)?,
                ffn_norm: addr(TensorRole::ResidFfnNorm, l)?,
                w1: w(TensorRole::MlpW1, l)?,
                w3: w(TensorRole::MlpW3, l)?,
                w2: w(TensorRole::MlpW2, l)?,
                kv: d.place(layers.len() as u32),
            });
        }
        let q2 = if self.screen { Some((w(TensorRole::HeadQ2Codes, None)?, w(TensorRole::HeadQ2Params, None)?)) } else { None };
        let s = |name: &str| scratch.get(name);
        let opt = |name: &str| scratch.buffers.get(name).map(|b| b.dev).unwrap_or(0);
        let step_rows = scratch.buffers.get("logits").map(|b| (b.bytes / (d.vocab as u64 * F32)) as u32).unwrap_or(1);
        let pass_rows = scratch.buffers.get("x").map_or(1, |b| b.bytes / bf16_rows(1, d.d_model)) as u32;
        if d.kv_ring != 0 && d.kv_ring < d.kv_ring_rows(pass_rows) {
            let why = format!("a ring of {} KV rows, and passes of {pass_rows} rows need {}", d.kv_ring, d.kv_ring_rows(pass_rows));
            return Err(ArchError::Unsupported(why));
        }
        let bufs = Bufs {
            x: s("x")?,
            xn: s("xn")?,
            qkv: s("qkv")?,
            attn: s("attn")?,
            gate: s("gate")?,
            mlp_h: s("mlp_h")?,
            streams: opt("streams"),
            post: opt("post"),
            fin: s("fin")?,
            logits: s("logits")?,
            sampled: s("sampled")?,
            cand_ids: opt("cand_ids"),
            cand_logits: opt("cand_logits"),
            win_ids: s("win_ids")?,
            win_tree: s("win_tree")?,
            win_moves: s("win_moves")?,
            pass_rows,
            step_rows,
        };
        let (embed, head, inv_freq) = (w(TensorRole::EmbedTok, None)?, w(TensorRole::HeadInt4, None)?, addr(TensorRole::RopeInvFreq, None)?);
        let shared = dflash::Shared { model: d.model(), embed, head, inv_freq, step_rows, ring_rows: d.kv_ring };
        Ok(BoundDense {
            dims: d.clone(),
            embed,
            head,
            final_norm: addr(TensorRole::FinalNorm, None)?,
            inv_freq,
            layers,
            q2,
            screen: None,
            dflash: d.drafter.as_ref().map(|dims| BoundDflash::bind(dims, shared, weights, scratch)).transpose()?,
            bufs,
            control: scratch.control,
        })
    }
}

impl ModelArch for DenseArch {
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
        let req = |role, layer: Option<u16>, format, shape: &[u32]| TensorReq { role, layer, format, shape: shape.to_vec() };
        // A second row in a norm is the norm after the sublayer; in the table, no rotation.
        let norm: &[u32] = if d.block.is_some() { &[2, d.d_model] } else { &[d.d_model] };
        // The matrices are this engine's 4-bit codes or, with the embeddings, those of Meta's release.
        let (tokens, matrix) = if recipe == RecipeId::PACKED_INT4 { (PackedInt4G256, PackedInt4G256) } else { (RawBf16, Int4G32T16) };
        let half = d.head_dim / 2;
        let table: &[u32] = if d.block.as_ref().is_some_and(MuseBlock::has_nope) { &[2, half] } else { &[half] };
        let mut out = vec![
            req(R::EmbedTok, None, tokens, &[d.vocab, d.d_model]),
            req(R::FinalNorm, None, RawBf16, &[d.d_model]),
            req(R::RopeInvFreq, None, RawF32, table),
            req(R::HeadInt4, None, matrix, &[d.vocab, d.d_model]),
        ];
        for l in 0..d.layers as u16 {
            let l = Some(l);
            out.push(req(R::ResidMixerNorm, l, RawBf16, norm));
            out.push(req(R::AttnQkv, l, matrix, &[d.qkv_rows() + d.gate_rows(), d.d_model]));
            out.push(req(R::AttnOproj, l, matrix, &[d.d_model, d.q_heads * d.head_dim]));
            out.push(req(R::ResidFfnNorm, l, RawBf16, norm));
            out.push(req(R::MlpW1, l, matrix, &[d.hidden, d.d_model]));
            out.push(req(R::MlpW3, l, matrix, &[d.hidden, d.d_model]));
            out.push(req(R::MlpW2, l, matrix, &[d.d_model, d.hidden]));
        }
        if self.screen {
            let (tiles, groups) = (d.vocab / 16, d.d_model / 64);
            out.push(req(R::HeadQ2Codes, None, Q2G64Codes, &[tiles, groups, 64]));
            out.push(req(R::HeadQ2Params, None, Q2G64Params, &[tiles, groups, 16, 2]));
        }
        out.extend(d.drafter.iter().flat_map(|drafter| drafter.required_tensors(d.d_model, d.vocab, d.layers)));
        out
    }

    fn state_geometry(&self) -> StateGeometry {
        let (kv_row_bytes, recurrent_bytes) = (self.dims.kv_row_bytes(), self.dims.kv_ring_bytes());
        StateGeometry { kv_layers: 1, kv_row_bytes, index_key_bytes: 0, recurrent_bytes, checkpoint_grid: 64, ring_entries: 1 }
    }

    /// The K and V of the layers with a window, where they have a ring ([`kv`]).
    fn state_by_position(&self) -> bool {
        self.dims.kv_ring != 0
    }

    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
        let d = &self.dims;
        let step_rows = limits.max_step_rows.clamp(1, SPK_MAX_WINDOW_ROWS) as u64;
        let m = (limits.max_prefill_rows as u64).max(step_rows).max(1);
        let mut b: Vec<(String, u64)> = vec![];
        let mut add = |name: &str, bytes: u64| b.push((name.to_string(), bytes.max(16)));
        add("x", m * d.d_model as u64 * BF16);
        add("xn", m * d.d_model as u64 * BF16);
        add("qkv", m * d.qkv_rows() as u64 * BF16);
        add("attn", m * (d.q_heads * d.head_dim) as u64 * BF16);
        add("gate", m * d.hidden as u64 * BF16);
        add("mlp_h", m * d.hidden as u64 * BF16);
        if d.block.is_some() {
            add("streams", m * 3 * d.d_model as u64 * BF16);
            add("post", m * d.d_model as u64 * BF16);
        }
        add("fin", step_rows * d.d_model as u64 * BF16);
        add("logits", step_rows * d.vocab as u64 * F32);
        add("sampled", step_rows.max(8) * 4);
        if self.screen {
            add("cand_ids", step_rows * SCREEN_CAP as u64 * 4);
            add("cand_logits", step_rows * SCREEN_CAP as u64 * F32);
        }
        // A window's token ids, its parents and the KV moves that commit its accepted path.
        add("win_ids", step_rows * 4);
        add("win_tree", step_rows * 4);
        add("win_moves", step_rows * 8);
        if let Some(drafter) = &d.drafter {
            drafter.scratch(d.d_model, d.vocab, m as u32, step_rows as u32, add);
        }
        ScratchPlan { buffers: b }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        Ok(Box::new(self.bind_dense(weights, scratch, recipe)?))
    }

    fn max_step_entries(&self) -> u32 {
        MAX_STEP_ENTRIES
    }

    fn needs_dense_kernels(&self) -> bool {
        true
    }

    fn needs_v3(&self) -> Vec<V3Op> {
        let d = &self.dims;
        d.block.as_ref().map_or(vec![], |_| muse::ops(self.packed, d.kv_ring != 0, d.drafter.is_some()))
    }
}

/// Rows `[first, first + n)` of a tiled weight, as a weight.
pub(crate) fn tile_rows(w: SpkWeight, first: u32, n: u32) -> Result<SpkWeight, ArchError> {
    if first % w.tile_rows != 0 || n % w.tile_rows != 0 || first + n > w.n {
        return Err(ArchError::BadShape(format!("rows {first} to {} of {} in tiles of {}", first + n, w.n, w.tile_rows)));
    }
    let tiles = |rows: u32| (rows / w.tile_rows) as u64 * w.stride_bytes;
    Ok(SpkWeight { dev: w.dev + tiles(first), bytes: tiles(n), n, ..w })
}

struct LayerW {
    attn_norm: Dev,
    qkv: SpkWeight,
    /// The projection of the gate on the attention's output (Muse-Glimmer).
    attn_gate: Option<SpkWeight>,
    o_proj: SpkWeight,
    ffn_norm: Dev,
    w1: SpkWeight,
    w3: SpkWeight,
    w2: SpkWeight,
    kv: Place,
}

struct Bufs {
    /// The residual rows, updated in place by the residual epilogues. (Muse-Glimmer: the output of
    /// a sublayer, whose norm is `post`; its residual rows are stream 0 of `streams`.)
    x: Dev,
    xn: Dev,
    qkv: Dev,
    attn: Dev,
    gate: Dev,
    mlp_h: Dev,
    streams: Dev,
    post: Dev,
    /// The final norm of the rows the head reads.
    fin: Dev,
    logits: Dev,
    sampled: Dev,
    cand_ids: Dev,
    cand_logits: Dev,
    win_ids: Dev,
    win_tree: Dev,
    win_moves: Dev,
    /// Rows of the largest pass: those `x` holds.
    pass_rows: u32,
    /// Rows `logits`, `fin` and the window buffers hold.
    step_rows: u32,
}

/// The Q2 screen as the engine enabled it.
#[derive(Clone, Copy)]
struct Screen {
    margin: f32,
    cap: u32,
}

/// Where the host writes a window before [`BoundDense::emit_window`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowBuffers {
    /// u32 `[rows]`: row `r`'s token (row 0 the window's input).
    pub ids: Dev,
    /// u32 `[rows]`: row `r`'s parent (`SPK_TREE_ROOT` for row 0), read when the window is a tree.
    pub tree: Dev,
    /// u32 `[rows, 2]`: `(from, to)` KV moves for [`BoundDense::emit_kv_moves`].
    pub moves: Dev,
    /// The most rows a window may have with this scratch.
    pub rows: u32,
}

/// The bound dense program.
pub struct BoundDense {
    dims: DenseDims,
    embed: SpkWeight,
    head: SpkWeight,
    final_norm: Dev,
    inv_freq: Dev,
    layers: Vec<LayerW>,
    q2: Option<(SpkWeight, SpkWeight)>,
    screen: Option<Screen>,
    dflash: Option<BoundDflash>,
    bufs: Bufs,
    control: ControlAddrs,
}

/// The rows of one pass and where they sit.
#[derive(Clone, Copy)]
enum Pass {
    /// Prompt rows at absolute positions, ids from the engine's id buffer.
    Prefill(PrefillRows),
    /// A decode step's chain at `ctl->position`, ids from `ctl->window_ids`.
    Step { rows: u32 },
    /// A window at `ctl->position`, ids (and parents, for a tree) from the window buffers.
    Window { rows: u32, tree: bool },
}

impl Pass {
    fn rows(self) -> u32 {
        match self {
            Pass::Prefill(p) => p.len,
            Pass::Step { rows } | Pass::Window { rows, .. } => rows,
        }
    }
}

/// The epilogue of a K03 / K04 launch.
#[derive(Clone, Copy)]
enum Epi {
    None,
    /// `y = W·x + add`, BF16 (`y` may be `add`: the residual, in place).
    Add(Dev),
    /// `y = silu(gate) ⊙ (W·x)`, BF16.
    SwiGlu(Dev),
}

pub(crate) const fn bf16_rows(rows: u32, width: u32) -> u64 {
    rows as u64 * width as u64 * BF16
}

impl BoundDense {
    pub fn dims(&self) -> &DenseDims {
        &self.dims
    }

    pub fn window_buffers(&self) -> WindowBuffers {
        WindowBuffers { ids: self.bufs.win_ids, tree: self.bufs.win_tree, moves: self.bufs.win_moves, rows: self.bufs.step_rows }
    }

    /// The trunk and the head over a speculation window of `rows` rows at `ctl->position`: row
    /// `r`'s token from [`WindowBuffers::ids`] and, when `tree`, its parent from
    /// [`WindowBuffers::tree`] (a chain otherwise). Row `r` writes its KV row at `position + r` and
    /// is rotated to `position + depth(r)`; it attends to the committed context and to itself and
    /// its ancestors. The head's logits of every row go to [`ProgramOutputs::logits`]. The control
    /// block is read, not advanced: the host verifies the window and commits its path.
    pub fn emit_window(&self, rows: u32, tree: bool, head: HeadMode, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows == 0 || rows > self.bufs.step_rows {
            return Err(ArchError::Unsupported(format!("a window of {rows} rows (this scratch holds {})", self.bufs.step_rows)));
        }
        if tree && self.dims.kv_ring != 0 {
            return Err(ArchError::Unsupported("a draft tree over a ring of KV rows".into()));
        }
        self.trunk(Pass::Window { rows, tree }, None, sink)?;
        self.final_norm(sink, rows)?;
        self.head(sink, head, self.bufs.fin, rows, self.control.ctl)
    }

    /// Commits the accepted path of the last window of `rows` rows: `n` `(from, to)` moves from
    /// [`WindowBuffers::moves`] copy whole KV rows (every layer, the drafter's too) inside the window, in
    /// order.
    pub fn emit_kv_moves(&self, rows: u32, n: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if n == 0 {
            return Ok(());
        }
        if rows > self.bufs.step_rows || n > rows {
            return Err(ArchError::Unsupported(format!("{n} moves in a window of {rows} rows")));
        }
        if self.dims.kv_ring != 0 {
            return Err(ArchError::Unsupported("moves in a ring of KV rows".into()));
        }
        let d = &self.dims;
        let a = SpkGqaKvArgs {
            moves: self.bufs.win_moves,
            ctl: self.control.ctl,
            slot: self.control.slot,
            ops: SPK_GQA_KV_MOVE,
            rows,
            from_ctl: 1,
            layers: d.kv_layers(),
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            n_moves: n,
            ..Default::default()
        };
        sink.launch_dense(&DenseCall::GqaKv(&a))?;
        Ok(())
    }

    /// The scratch has room for the `rows` rows of a prefill pass.
    fn check_pass(&self, rows: u32) -> Result<(), ArchError> {
        if rows > self.bufs.pass_rows {
            return Err(ArchError::Unsupported(format!("a pass of {rows} rows (scratch holds {})", self.bufs.pass_rows)));
        }
        Ok(())
    }

    fn ctl_of(&self, pass: Pass) -> Dev {
        match pass {
            Pass::Prefill(_) => 0,
            _ => self.control.ctl,
        }
    }

    fn linear(&self, sink: &mut dyn Backend, pass: Pass, w: SpkWeight, x: Dev, y: Dev, epi: Epi) -> Result<(), ArchError> {
        let (epilogue, add) = match epi {
            Epi::None => (SPK_EPI_NONE, 0),
            Epi::Add(a) => (SPK_EPI_ADD_BF16, a),
            Epi::SwiGlu(g) => (SPK_EPI_SWIGLU_BF16, g),
        };
        let a = SpkLinearArgs { w, x, y, add, ctl: self.ctl_of(pass), epilogue, rows: pass.rows(), row_sel: SPK_ROWS_ALL, ksplit: 1, ..Default::default() };
        let call = match pass {
            Pass::Prefill(_) => KernelCall::LinearPrefill(&a),
            _ => KernelCall::LinearDecode(&a),
        };
        sink.launch(&call)?;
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

    /// Where the rows of `pass` stand.
    fn rows_at(&self, pass: Pass) -> SpkRowsAt {
        let (start_position, from_ctl, _) = self.at(pass);
        SpkRowsAt { ctl: self.ctl_of(pass), slot: self.control.slot, start_position, rows: pass.rows(), from_ctl, ..Default::default() }
    }

    /// `(start_position, from_ctl, tree)` of the attention launches of `pass`.
    fn at(&self, pass: Pass) -> (u64, u32, Dev) {
        match pass {
            Pass::Prefill(p) => (p.start, 0, 0),
            Pass::Step { .. } => (0, 1, 0),
            Pass::Window { tree, .. } => (0, 1, if tree { self.bufs.win_tree } else { 0 }),
        }
    }

    /// The final norm of `rows` rows of the trunk's output, into `fin`.
    fn final_norm(&self, sink: &mut dyn Backend, rows: u32) -> Result<(), ArchError> {
        match self.dims.block {
            None => self.norm(sink, rows, self.bufs.x, self.final_norm, self.bufs.fin),
            Some(_) => Ok(sink.launch(&KernelCall::ResidNorm(&self.stream(rows, None, Some((self.final_norm, self.bufs.fin)))))?),
        }
    }

    /// K01: the embeddings of `pass`'s tokens, into the wide residual or into plain rows.
    fn embed(&self, sink: &mut dyn Backend, pass: Pass, streams: Dev, plain: Dev) -> Result<(), ArchError> {
        let ids = match pass {
            Pass::Prefill(_) => self.control.ids,
            Pass::Step { .. } => 0,
            Pass::Window { .. } => self.bufs.win_ids,
        };
        if self.is_packed() {
            return self.embed_packed(sink, ids, streams, pass.rows());
        }
        let a = SpkEmbedGatherArgs {
            ctl: self.control.ctl,
            ids,
            table: self.embed,
            streams,
            plain,
            rows: pass.rows(),
            d_model: self.dims.d_model,
            ..Default::default()
        };
        sink.launch(&KernelCall::EmbedGather(&a))?;
        Ok(())
    }

    /// K15 of the layer at `kv`: rotate q and k, append K and V.
    fn kv_args(&self, pass: Pass, kv: Place) -> SpkGqaKvArgs {
        let (d, (start_position, from_ctl, tree)) = (&self.dims, self.at(pass));
        SpkGqaKvArgs {
            qkv: self.bufs.qkv,
            inv_freq: self.inv_freq,
            tree,
            moves: 0,
            ctl: self.ctl_of(pass),
            slot: self.control.slot,
            start_position,
            ops: SPK_GQA_ROPE_APPEND,
            rows: pass.rows(),
            from_ctl,
            layer: kv.layer,
            layers: kv.layers,
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            n_moves: 0,
            reserved: 0,
        }
    }

    /// K16 of the layer at `kv`.
    fn attend_args(&self, pass: Pass, kv: Place) -> SpkGqaAttendArgs {
        let (d, (start_position, from_ctl, tree)) = (&self.dims, self.at(pass));
        SpkGqaAttendArgs {
            qkv: self.bufs.qkv,
            out: self.bufs.attn,
            tree,
            ctl: self.ctl_of(pass),
            slot: self.control.slot,
            start_position,
            rows: pass.rows(),
            from_ctl,
            layer: kv.layer,
            layers: kv.layers,
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            reserved: 0,
        }
    }

    /// The blocks over `pass.rows()` rows, leaving the residual rows for the final norm, and for `drafter`
    /// what it reads of them.
    fn trunk(&self, pass: Pass, drafter: Option<&BoundDflash>, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if let Some(m) = &self.dims.block {
            return self.muse_trunk(m, pass, drafter, sink);
        }
        self.plain_trunk(pass, std::iter::once((pass, self.control.slot, 0)), sink)
    }

    /// The projections share all rows. K15 and K16 see only one slot and its own
    /// absolute position range, even when that range starts in a restored prefix.
    fn plain_trunk(&self, pass: Pass, segments: impl Iterator<Item = (Pass, Dev, u32)> + Clone, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, rows) = (&self.bufs, pass.rows());
        self.embed(sink, pass, 0, b.x)?;
        for w in &self.layers {
            self.norm(sink, rows, b.x, w.attn_norm, b.xn)?;
            self.linear(sink, pass, w.qkv, b.xn, b.qkv, Epi::None)?;
            for (local, slot, first) in segments.clone() {
                let qkv = b.qkv + bf16_rows(first, self.dims.qkv_rows());
                let out = b.attn + bf16_rows(first, self.dims.q_heads * self.dims.head_dim);
                sink.launch_dense(&DenseCall::GqaKv(&SpkGqaKvArgs { slot, qkv, ..self.kv_args(local, w.kv) }))?;
                sink.launch_dense(&DenseCall::GqaAttend(&SpkGqaAttendArgs { slot, qkv, out, ..self.attend_args(local, w.kv) }))?;
            }
            self.linear(sink, pass, w.o_proj, b.attn, b.x, Epi::Add(b.x))?;
            self.norm(sink, rows, b.x, w.ffn_norm, b.xn)?;
            self.linear(sink, pass, w.w1, b.xn, b.gate, Epi::None)?;
            self.linear(sink, pass, w.w3, b.xn, b.mlp_h, Epi::SwiGlu(b.gate))?;
            self.linear(sink, pass, w.w2, b.mlp_h, b.x, Epi::Add(b.x))?;
        }
        Ok(())
    }

    /// K13 over `rows` rows at `x`: the full INT4 head into `logits`, the Q2 screen and its exact
    /// rescore into the candidate buffers, or both (`Audit`).
    fn head(&self, sink: &mut dyn Backend, mode: HeadMode, x: Dev, rows: u32, ctl: Dev) -> Result<(), ArchError> {
        let b = &self.bufs;
        let mut a = SpkHeadArgs { head: self.head, x, ctl, rows, row_sel: SPK_ROWS_ALL, ..Default::default() };
        if mode != HeadMode::Screen {
            a.ops |= SPK_HEAD_FULL;
            a.logits = b.logits;
        }
        if mode != HeadMode::Full {
            let (Some(s), Some((codes, params))) = (self.screen, self.q2) else {
                return Err(ArchError::Unsupported("the Q2 screen is not enabled".into()));
            };
            a.ops |= SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
            (a.q2_codes, a.q2_params, a.cand_ids, a.cand_logits) = (codes, params, b.cand_ids, b.cand_logits);
            (a.margin, a.cap, a.min_rank) = (s.margin, s.cap, SCREEN_MIN_RANK);
        }
        sink.launch(&KernelCall::HeadScreen(&a))?;
        match &self.dims.block {
            Some(m) => self.muse_logits(m, mode, rows, sink),
            None => Ok(()),
        }
    }

    /// K14 over `rows` rows: sampling (from the screen's candidates or the logits) into `sampled`,
    /// verification of the window against its drafts, or both.
    fn sample_verify(&self, sink: &mut dyn Backend, ops: u32, rows: u32, candidates: bool) -> Result<(), ArchError> {
        let b = &self.bufs;
        let cap = self.screen.filter(|_| candidates).map_or(0, |s| s.cap);
        let a = SpkSampleArgs {
            ctl: self.control.ctl,
            cand_ids: if candidates { b.cand_ids } else { 0 },
            cand_logits: if candidates { b.cand_logits } else { 0 },
            logits: b.logits,
            sampled: b.sampled,
            ops,
            rows,
            cap,
            vocab: self.dims.vocab,
            ring_entries: 1,
            ..Default::default()
        };
        sink.launch(&KernelCall::SampleVerify(&a))?;
        Ok(())
    }

    /// The artifact's drafter, for a program that has anything to do for it.
    fn drafter(&self, needed: bool) -> Result<Option<&BoundDflash>, ArchError> {
        match &self.dflash {
            None if needed => Err(ArchError::Unsupported("this dense artifact has no drafter".into())),
            d => Ok(d.as_ref().filter(|_| needed)),
        }
    }

    /// The drafts for the next window, when K14 has said where it begins.
    fn draft(&self, drafter: Option<&BoundDflash>, n: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        match drafter {
            Some(d) if n > 0 => d.draft(n, sink),
            _ => Ok(()),
        }
    }
}

impl BoundArch for BoundDense {
    fn packs_prefill(&self) -> bool {
        self.dims.block.is_none() && self.dflash.is_none() && self.dims.kv_ring == 0
    }

    fn emit_prefill_pass(&self, prefill: PrefillPass<'_>, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if let &[rows] = prefill.prompts() {
            return self.emit_prefill(rows, sink);
        }
        if !self.packs_prefill() || prefill.prompts().iter().any(|p| p.mtp) {
            return Err(ArchError::Unsupported("packed prefill requires plain dense GQA".into()));
        }
        self.check_pass(prefill.rows())?;
        let pass = Pass::Prefill(PrefillRows { len: prefill.rows(), ..prefill.prompts()[0] });
        let segments = prefill.segments().map(|s| (Pass::Prefill(s.prompt), s.slot(&self.control), s.first));
        self.plain_trunk(pass, segments, sink)
    }

    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows.len == 0 {
            return Err(ArchError::Unsupported("empty prefill pass".into()));
        }
        self.check_pass(rows.len)?;
        let (pass, drafter) = (Pass::Prefill(rows), self.drafter(rows.mtp)?);
        self.trunk(pass, drafter, sink)?;
        let at = self.rows_at(pass);
        if let Some(d) = drafter {
            d.track(at, sink)?;
        }
        if self.dims.kv_ring != 0 && rows.checkpoints != GridBitmap::default() {
            let ControlAddrs { checkpoint_bitmap, checkpoint_out, .. } = self.control;
            sink.launch_v3(&V3Call::KeepRing(&SpkRowsAt { checkpoint_bitmap, checkpoint_out, ..at }))?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let drafter = self.drafter(shape.drafter != Drafter::Off)?;
        if shape.entries as u32 != MAX_STEP_ENTRIES {
            return Err(ArchError::Unsupported(format!("a dense step program of {} slots (K15 and K16 take one)", shape.entries)));
        }
        let rows = 1 + shape.k as u32;
        // The control block names the window's ids and K14 verifies at most 8 rows.
        if rows > self.bufs.step_rows.min(8) {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, self.bufs.step_rows.min(8) - 1)));
        }
        let pass = Pass::Step { rows };
        if matches!(shape.part, StepPart::Whole | StepPart::TargetOnly) {
            self.trunk(pass, drafter, sink)?;
            self.final_norm(sink, rows)?;
        }
        if shape.part != StepPart::DraftOnly {
            self.head(sink, shape.head, self.bufs.fin, rows, self.control.ctl)?;
        }
        let (ops, candidates) = match shape.part {
            StepPart::TargetOnly | StepPart::HeadOnly => return Ok(()),
            StepPart::DraftOnly => (SPK_SV_VERIFY, false),
            StepPart::Whole => (SPK_SV_SAMPLE | SPK_SV_VERIFY, shape.head != HeadMode::Full),
        };
        // Here and not with the trunk: a step that the host samples once more comes back to this part, after
        // drafts that began at the wrong token and left their rows in the places of the window's.
        if let Some(d) = drafter {
            d.track(self.rows_at(pass), sink)?;
        }
        self.sample_verify(sink, ops, rows, candidates)?;
        self.draft(drafter, shape.drafter.drafts(), sink)
    }

    fn outputs(&self) -> ProgramOutputs {
        ProgramOutputs { logits: self.bufs.logits, sampled: self.bufs.sampled }
    }

    fn enable_screen(&mut self, margin: f32, cap: u32) -> bool {
        // The margin is a distance between raw logits; behind a softcap it would mean another.
        let raw = self.dims.block.is_none();
        let fits = raw && self.q2.is_some() && self.bufs.cand_ids != 0 && (1..=SCREEN_CAP).contains(&cap) && margin.is_finite() && margin >= 0.0;
        if fits {
            self.screen = Some(Screen { margin, cap });
        }
        fits
    }
}

/// The dense architecture an artifact declares.
pub fn dense_from_store(store: &dyn WeightStore) -> Result<Arc<DenseArch>, ArchError> {
    Ok(Arc::new(DenseArch::from_store(store)?))
}

/// The special tokens of a Tekken vocabulary (`<s>`, `</s>`), as the hybrid's.
pub const BOS: TokenId = 1;
pub const EOS: TokenId = 2;

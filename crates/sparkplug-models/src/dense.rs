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
//! without positions, and a softcap on the logits.
//!
//! **State.** One KV arena per slot (`kv_layers = 1`) whose position-major rows pack every layer's
//! K and V in BF16 ([`gqa_kv_row_bytes`]), so a model may have any number of layers; no indexer
//! keys, no recurrent state. A prefix therefore resumes at any position, and rolling back is
//! moving `context_len`.
//!
//! **Windows.** The engine runs this architecture at K = 0 (it has no drafter). Speculation
//! windows of up to 16 rows — chains and draft trees, ADR-011's K = 6…12 — are run through
//! [`BoundDense::emit_window`] and committed with [`BoundDense::emit_kv_moves`].
use std::sync::Arc;

use serde_json::Value;
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole, TensorView, WeightStore};

use crate::hybrid::{spk_weight, SCREEN_CAP, SCREEN_MIN_RANK};
use crate::rope::RopeParams;

mod host;
mod muse;

pub use muse::MuseBlock;

/// The largest context the engine serves.
pub const MAX_CONTEXT_CAP: u32 = 524_288;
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
    pub bos: TokenId,
    /// The tokens that end a generation. The engine stops at the first ([`ArchSpec::eos`]); a
    /// request stops at the others when they are among its stop tokens.
    pub eos: Vec<TokenId>,
}

/// The canonical parameters this runtime reads (WEIGHT_FORMAT.md §5.1).
const PARAMS: [&str; 17] = [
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
        let d = DenseDims {
            d_model: int("dim")?,
            vocab: int("vocab_size")?,
            layers,
            q_heads: int("n_heads")?,
            kv_heads: int("n_kv_heads")?,
            head_dim: int("head_dim")?,
            hidden: int("hidden_dim")?,
            eps: v["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            max_context: v["max_position_embeddings"].as_u64().unwrap_or(MAX_CONTEXT_CAP as u64).min(MAX_CONTEXT_CAP as u64) as u32,
            rope: RopeParams::from_params(&v)?,
            block: if v["block"].is_null() { None } else { Some(MuseBlock::from_params(&v["block"], layers)?) },
            bos: if v["bos_token_id"].is_null() { BOS } else { token(&v["bos_token_id"])? },
            eos: match v["eos_token_ids"].as_array() {
                None => vec![EOS],
                Some(ids) => ids.iter().map(token).collect::<Result<_, _>>()?,
            },
        };
        if d.layers == 0 || d.q_heads == 0 || d.kv_heads == 0 || d.q_heads % d.kv_heads != 0 {
            return Err(ArchError::BadShape(format!("{} q heads over {} KV heads in {} layers", d.q_heads, d.kv_heads, d.layers)));
        }
        if d.head_dim == 0 || d.head_dim % 2 != 0 {
            return Err(ArchError::BadShape(format!("head_dim {} is not even", d.head_dim)));
        }
        if d.eos.is_empty() || d.eos.iter().chain([&d.bos]).any(|&t| t >= d.vocab) {
            return Err(ArchError::BadShape(format!("special tokens {} and {:?} in a vocabulary of {}", d.bos, d.eos, d.vocab)));
        }
        Ok(d)
    }

    /// Rows of the fused QKV projection: the q heads, then the k heads, then the v heads. (Then
    /// [`DenseDims::gate_rows`].)
    pub fn qkv_rows(&self) -> u32 {
        (self.q_heads + 2 * self.kv_heads) * self.head_dim
    }

    /// Bytes of one position of the KV arena: K and V of every layer, BF16.
    pub fn kv_row_bytes(&self) -> u32 {
        gqa_kv_row_bytes(self.layers, self.kv_heads, self.head_dim)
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
}

impl DenseArch {
    /// The architecture of a dense GQA artifact (`DENSE_GQA` or `TINY_DENSE`).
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
        let screen = store.tensor(TensorRole::HeadQ2Codes, None).is_ok() && store.tensor(TensorRole::HeadQ2Params, None).is_ok();
        let spec = ArchSpec {
            name: id.name(),
            vocab_size: dims.vocab,
            d_model: dims.d_model,
            n_blocks: dims.layers as u16,
            max_context: dims.max_context,
            // No drafter: the engine decodes exactly (ADR-012 E-D1). Windows are `emit_window`'s.
            max_k: 0,
            // Nor host drafts: the engine's host windows (`HostDrafter`) are the hybrid's.
            max_window_k: 0,
            bos: dims.bos,
            eos: dims.eos[0],
            // Muse-Glimmer's chat format is not one this engine renders.
            dialect: if dims.block.is_some() { ChatDialect::Raw } else { ChatDialect::MistralV15 },
        };
        Ok(DenseArch { id, spec, dims, screen })
    }

    /// [`ModelArch::bind`] without the box: the windows of [`BoundDense`] are not part of the
    /// engine's interface.
    pub fn bind_dense(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<BoundDense, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
        }
        let d = &self.dims;
        let get = |role: TensorRole, layer: Option<u16>| -> Result<TensorView<'_>, ArchError> {
            weights.tensor(role, layer).map_err(|e| ArchError::MissingTensor(format!("{role:?} layer {layer:?}: {e}")))
        };
        // Every tensor as `required_tensors` describes it: a converter of another layout is caught
        // here, not by a kernel reading the wrong rows.
        for req in self.required_tensors(recipe) {
            let v = get(req.role, req.layer)?;
            if v.desc.format() != Some(req.format) || v.desc.dims() != req.shape.as_slice() {
                return Err(ArchError::BadShape(format!(
                    "{:?} layer {:?}: {:?} {:?}, expected {:?} {:?}",
                    req.role,
                    req.layer,
                    v.desc.format(),
                    v.desc.dims(),
                    req.format,
                    req.shape
                )));
            }
        }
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
            });
        }
        let q2 = if self.screen { Some((w(TensorRole::HeadQ2Codes, None)?, w(TensorRole::HeadQ2Params, None)?)) } else { None };
        let s = |name: &str| scratch.get(name);
        let opt = |name: &str| scratch.buffers.get(name).map(|b| b.dev).unwrap_or(0);
        let step_rows = scratch.buffers.get("logits").map(|b| (b.bytes / (d.vocab as u64 * F32)) as u32).unwrap_or(1);
        let bufs = Bufs {
            x: s("x")?,
            xn: s("xn")?,
            qkv: s("qkv")?,
            attn: s("attn")?,
            gate: s("gate")?,
            mlp_h: s("mlp_h")?,
            streams: opt("streams"),
            attn_gate: opt("attn_gate"),
            post: opt("post"),
            fin: s("fin")?,
            logits: s("logits")?,
            sampled: s("sampled")?,
            cand_ids: opt("cand_ids"),
            cand_logits: opt("cand_logits"),
            win_ids: s("win_ids")?,
            win_tree: s("win_tree")?,
            win_moves: s("win_moves")?,
            step_rows,
        };
        Ok(BoundDense {
            dims: d.clone(),
            embed: w(TensorRole::EmbedTok, None)?,
            head: w(TensorRole::HeadInt4, None)?,
            final_norm: addr(TensorRole::FinalNorm, None)?,
            inv_freq: addr(TensorRole::RopeInvFreq, None)?,
            layers,
            q2,
            screen: None,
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

    fn required_tensors(&self, _recipe: RecipeId) -> Vec<TensorReq> {
        use TensorFormat::*;
        use TensorRole as R;
        let d = &self.dims;
        let req = |role, layer: Option<u16>, format, shape: &[u32]| TensorReq { role, layer, format, shape: shape.to_vec() };
        // A second row in a norm is the norm after the sublayer; in the table, no rotation.
        let norm: &[u32] = if d.block.is_some() { &[2, d.d_model] } else { &[d.d_model] };
        let half = d.head_dim / 2;
        let table: &[u32] = if d.block.as_ref().is_some_and(MuseBlock::has_nope) { &[2, half] } else { &[half] };
        let mut out = vec![
            req(R::EmbedTok, None, RawBf16, &[d.vocab, d.d_model]),
            req(R::FinalNorm, None, RawBf16, &[d.d_model]),
            req(R::RopeInvFreq, None, RawF32, table),
            req(R::HeadInt4, None, Int4G32T16, &[d.vocab, d.d_model]),
        ];
        for l in 0..d.layers as u16 {
            let l = Some(l);
            out.push(req(R::ResidMixerNorm, l, RawBf16, norm));
            out.push(req(R::AttnQkv, l, Int4G32T16, &[d.qkv_rows() + d.gate_rows(), d.d_model]));
            out.push(req(R::AttnOproj, l, Int4G32T16, &[d.d_model, d.q_heads * d.head_dim]));
            out.push(req(R::ResidFfnNorm, l, RawBf16, norm));
            out.push(req(R::MlpW1, l, Int4G32T16, &[d.hidden, d.d_model]));
            out.push(req(R::MlpW3, l, Int4G32T16, &[d.hidden, d.d_model]));
            out.push(req(R::MlpW2, l, Int4G32T16, &[d.d_model, d.hidden]));
        }
        if self.screen {
            let (tiles, groups) = (d.vocab / 16, d.d_model / 64);
            out.push(req(R::HeadQ2Codes, None, Q2G64Codes, &[tiles, groups, 64]));
            out.push(req(R::HeadQ2Params, None, Q2G64Params, &[tiles, groups, 16, 2]));
        }
        out
    }

    fn state_geometry(&self) -> StateGeometry {
        StateGeometry { kv_layers: 1, kv_row_bytes: self.dims.kv_row_bytes(), index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 1 }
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
            add("attn_gate", m * d.gate_rows() as u64 * F32);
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
        ScratchPlan { buffers: b }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        Ok(Box::new(self.bind_dense(weights, scratch, recipe)?))
    }

    fn needs_dense_kernels(&self) -> bool {
        true
    }
}

/// Rows `[first, first + n)` of a tiled weight, as a weight.
fn tile_rows(w: SpkWeight, first: u32, n: u32) -> Result<SpkWeight, ArchError> {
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
    attn_gate: Dev,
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
    /// `y = W·x`, f32.
    F32,
    /// `y = W·x + add`, BF16 (`y` may be `add`: the residual, in place).
    Add(Dev),
    /// `y = silu(gate) ⊙ (W·x)`, BF16.
    SwiGlu(Dev),
}

const fn bf16_rows(rows: u32, width: u32) -> u64 {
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
        self.trunk(Pass::Window { rows, tree }, sink)?;
        self.final_norm(sink, rows)?;
        self.head(sink, head, self.bufs.fin, rows, self.control.ctl)
    }

    /// Commits the accepted path of the last window of `rows` rows: `n` `(from, to)` moves from
    /// [`WindowBuffers::moves`] copy whole KV rows (every layer) inside the window, in order.
    pub fn emit_kv_moves(&self, rows: u32, n: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if n == 0 {
            return Ok(());
        }
        if rows > self.bufs.step_rows || n > rows {
            return Err(ArchError::Unsupported(format!("{n} moves in a window of {rows} rows")));
        }
        let d = &self.dims;
        let a = SpkGqaKvArgs {
            moves: self.bufs.win_moves,
            ctl: self.control.ctl,
            slot: self.control.slot,
            ops: SPK_GQA_KV_MOVE,
            rows,
            from_ctl: 1,
            layers: d.layers,
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            n_moves: n,
            ..Default::default()
        };
        sink.launch_dense(&DenseCall::GqaKv(&a))?;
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
            Epi::F32 => (SPK_EPI_F32, 0),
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
            Some(_) => self.stream(sink, rows, None, Some((self.final_norm, self.bufs.fin))),
        }
    }

    /// Row `r` of the trunk's output.
    fn residual_row(&self, r: u32) -> Dev {
        let d = self.dims.d_model;
        match self.dims.block {
            None => self.bufs.x + bf16_rows(r, d),
            Some(_) => self.bufs.streams + bf16_rows(r, 3 * d),
        }
    }

    /// K01: the embeddings of `pass`'s tokens, into the wide residual or into plain rows.
    fn embed(&self, sink: &mut dyn Backend, pass: Pass, streams: Dev, plain: Dev) -> Result<(), ArchError> {
        let ids = match pass {
            Pass::Prefill(_) => self.control.ids,
            Pass::Step { .. } => 0,
            Pass::Window { .. } => self.bufs.win_ids,
        };
        let a = SpkEmbedGatherArgs { ctl: self.control.ctl, ids, table: self.embed, streams, plain, rows: pass.rows(), d_model: self.dims.d_model };
        sink.launch(&KernelCall::EmbedGather(&a))?;
        Ok(())
    }

    /// K15 of `layer`: rotate q and k, append K and V.
    fn kv_args(&self, pass: Pass, layer: u32) -> SpkGqaKvArgs {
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
            layer,
            layers: d.layers,
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            n_moves: 0,
            reserved: 0,
        }
    }

    /// K16 of `layer`.
    fn attend_args(&self, pass: Pass, layer: u32) -> SpkGqaAttendArgs {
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
            layer,
            layers: d.layers,
            q_heads: d.q_heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            reserved: 0,
        }
    }

    /// The blocks over `pass.rows()` rows, leaving the residual rows for the final norm.
    fn trunk(&self, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if let Some(m) = &self.dims.block {
            return self.muse_trunk(m, pass, sink);
        }
        let (b, rows) = (&self.bufs, pass.rows());
        self.embed(sink, pass, 0, b.x)?;
        for (l, w) in self.layers.iter().enumerate() {
            self.norm(sink, rows, b.x, w.attn_norm, b.xn)?;
            self.linear(sink, pass, w.qkv, b.xn, b.qkv, Epi::None)?;
            sink.launch_dense(&DenseCall::GqaKv(&self.kv_args(pass, l as u32)))?;
            sink.launch_dense(&DenseCall::GqaAttend(&self.attend_args(pass, l as u32)))?;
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
            reserved: 0,
        };
        sink.launch(&KernelCall::SampleVerify(&a))?;
        Ok(())
    }
}

impl BoundArch for BoundDense {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows.len == 0 {
            return Err(ArchError::Unsupported("empty prefill pass".into()));
        }
        if rows.mtp {
            return Err(ArchError::Unsupported("the dense architecture has no MTP drafter".into()));
        }
        self.trunk(Pass::Prefill(rows), sink)?;
        if rows.want_logits {
            let last = self.residual_row(rows.len - 1);
            self.norm(sink, 1, last, self.final_norm, self.bufs.fin)?;
            return self.head(sink, HeadMode::Full, self.bufs.fin, 1, 0);
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if shape.drafter != Drafter::Off {
            return Err(ArchError::Unsupported("the dense architecture has no drafter".into()));
        }
        let rows = 1 + shape.k as u32;
        // The control block names the window's ids and K14 verifies at most 8 rows.
        if rows > self.bufs.step_rows.min(8) {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, self.bufs.step_rows.min(8) - 1)));
        }
        if matches!(shape.part, StepPart::Whole | StepPart::TargetOnly) {
            self.trunk(Pass::Step { rows }, sink)?;
            self.final_norm(sink, rows)?;
        }
        if shape.part != StepPart::DraftOnly {
            self.head(sink, shape.head, self.bufs.fin, rows, self.control.ctl)?;
        }
        match shape.part {
            StepPart::TargetOnly | StepPart::HeadOnly => Ok(()),
            StepPart::DraftOnly => self.sample_verify(sink, SPK_SV_VERIFY, rows, false),
            StepPart::Whole => self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, rows, shape.head != HeadMode::Full),
        }
    }

    fn emit_first(&self, _rows: PrefillRows, first: FirstToken, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if first.drafter != Drafter::Off {
            return Err(ArchError::Unsupported("the dense architecture has no drafter".into()));
        }
        if first.sample {
            self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, 1, false)?;
        }
        Ok(())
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

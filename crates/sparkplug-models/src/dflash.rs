//! Meta's DFlash-2 drafter for Muse-Glimmer, as launches (docs/MUSE_W7.md §4).
//!
//! It proposes a block of tokens in one pass. The rows of a block are the last token and a mask in the
//! place of every token to come. They see each other, and they see the text before them through what the
//! model made of it: the outputs of a few of the model's layers, the taps.
//!
//! ```text
//! for every token that the model reads:                                      [`BoundDflash::track`]
//!   c = rms_norm(W_tap · [tap₀ ‖ tap₁ ‖ …]) · norm                           K19 copy_rows, K03, K02
//!   in every layer: k, v = W_k·c, W_v·c; norm and rotate k; K, V → arena     K03, K15 qkv_append
//!
//! for a block at the position after them:                                    [`BoundDflash::draft`]
//!   h = the embedding of the last token, or of the mask                      K01 embed_packed
//!   in every layer:
//!     x = rms_norm(h) · norm;  κ = W_κ · x                                   K02, K03
//!     h = h + conv(W_o · attention(conv(x, κ)), κ′)                          K19 grouped_conv, K03, K15, K16 attend_block
//!     the same with the SwiGLU MLP
//!   z = head · rms_norm(h) · norm                                            K02, K13
//!   draft r = the best token for row r, given the one before it              K19 select_drafts
//! ```
//!
//! The drafter has no embeddings, no head and no frequencies of its own: they are the model's. Its K and V
//! stand behind the model's in the rows of the slot's arena ([`KvSpan`]), so a slot that is copied, resumed
//! or rolled back has both. Where the model's layers with a window have a ring, they stand behind those.
//!
//! **What a draft is.** A guess: K14 keeps it if it is the token that the model's row before it samples, at
//! every temperature. So the text is the same with a drafter and without, whatever the drafter says.
use serde_json::Value;
use sparkplug_core::arch::{ControlAddrs, ScratchMap, TensorReq, WindowLimits};
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::*;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::TokenId;
use sparkplug_core::weights::{TensorFormat, TensorRole as R, TensorView, WeightStore, LAYER_GLOBAL};

use crate::dense::{bf16_rows, tile_rows};
use crate::hybrid::spk_weight;
use crate::{fits, positive};

const ELEM: u32 = Elem::Bf16 as u32;

/// What the drafter launches beyond what the model does.
pub(crate) const OPS: [V3Op; 5] = [V3Op::CopyRows, V3Op::QkvAppend, V3Op::AttendBlock, V3Op::GroupedConv, V3Op::SelectDrafts];
/// The same where its K and V stand in a ring.
pub(crate) const RING_OPS: [V3Op; 5] = [V3Op::CopyRows, V3Op::QkvInRing, V3Op::BlockInRing, V3Op::GroupedConv, V3Op::SelectDrafts];

/// The drafter's own dimensions: the canonical parameters' `drafter` object (WEIGHT_FORMAT.md §5.1).
#[derive(Debug, Clone, PartialEq)]
pub struct DflashDims {
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub hidden: u32,
    pub eps: f32,
    /// By layer: how far a row attends back, itself included; `None` is all the way.
    pub windows: Vec<Option<u32>>,
    /// The layers of the model whose outputs it reads, in ascending order.
    pub taps: Vec<u32>,
    pub mask: TokenId,
    /// Rows of the blocks it was trained on: one more than their drafts.
    pub block: u32,
    /// Rows that a convolution reaches over, the current one included.
    pub conv_taps: u32,
    pub conv_groups: u32,
    pub rank: u32,
    pub top_k: u32,
    /// Where its K and V stand: in the rows of the arena or, if there is one, in those of the ring.
    pub kv: KvSpan,
}

/// The model's dimensions, as far as they are the drafter's too.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Model {
    pub d_model: u32,
    pub vocab: u32,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

impl DflashDims {
    /// Reads the object, which has to be complete and to have nothing that this program does not know.
    pub(crate) fn from_params(p: &Value, model: Model) -> Result<DflashDims, ArchError> {
        const KEYS: [&str; 14] = [
            "kind",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "head_dim",
            "hidden_dim",
            "norm_eps",
            "layer_windows",
            "target_layers",
            "mask_token_id",
            "block_size",
            "conv_taps",
            "conv_groups",
            "selector",
        ];
        let bad = |what: String| ArchError::BadShape(format!("params.json: drafter: {what}"));
        let Some(map) = p.as_object() else { return Err(bad(format!("{p}"))) };
        if p["kind"] != "dflash2" {
            return Err(ArchError::Unsupported(format!("params.json: a drafter of kind {} (this runtime has dflash2)", p["kind"])));
        }
        let unknown = map.keys().find(|k| !KEYS.contains(&k.as_str()));
        if let Some(k) = unknown.or_else(|| p["selector"].as_object()?.keys().find(|k| !["rank", "top_k"].contains(&k.as_str()))) {
            return Err(ArchError::Unsupported(format!("params.json: drafter: `{k}` is not known to this runtime")));
        }
        let number = |v: &Value| v.as_u64().and_then(|x| u32::try_from(x).ok());
        // None of its sizes can be zero.
        let size = |v: &Value, k: &str| number(&v[k]).filter(|x| *x > 0).ok_or_else(|| bad(format!("{k} is {}", v[k])));
        let list = |k: &str| p[k].as_array().ok_or_else(|| bad(format!("{k} is {}", p[k])));
        let window = |v: &Value| match (v, number(v)) {
            (Value::Null, _) => Ok(None),
            (_, Some(w)) if w > 0 => Ok(Some(w)),
            _ => Err(bad(format!("layer_windows holds {v}"))),
        };
        let mut d = DflashDims {
            layers: size(p, "n_layers")?,
            q_heads: size(p, "n_heads")?,
            kv_heads: size(p, "n_kv_heads")?,
            head_dim: size(p, "head_dim")?,
            hidden: size(p, "hidden_dim")?,
            eps: positive(&p["norm_eps"]).ok_or_else(|| bad(format!("norm_eps is {}", p["norm_eps"])))?,
            windows: list("layer_windows")?.iter().map(window).collect::<Result<_, _>>()?,
            taps: list("target_layers")?.iter().map(|v| number(v).ok_or_else(|| bad(format!("target_layers holds {v}")))).collect::<Result<_, _>>()?,
            mask: number(&p["mask_token_id"]).filter(|t| *t < model.vocab).ok_or_else(|| bad(format!("mask_token_id is {}", p["mask_token_id"])))?,
            block: size(p, "block_size")?,
            conv_taps: size(p, "conv_taps")?,
            conv_groups: size(p, "conv_groups")?,
            rank: size(&p["selector"], "rank")?,
            top_k: size(&p["selector"], "top_k")?,
            kv: KvSpan::default(),
        };
        let wrong = [
            (d.windows.len() != d.layers as usize, format!("{} windows for {} layers", d.windows.len(), d.layers)),
            (d.q_heads % d.kv_heads != 0, format!("{} q heads over {} KV heads", d.q_heads, d.kv_heads)),
            // They turn by the model's frequencies.
            (d.head_dim != model.head_dim, format!("heads of {}, the model's are of {}", d.head_dim, model.head_dim)),
            // What transformers gives for the last layer is not its output, but that after the final norm.
            (
                d.taps.is_empty() || d.taps.windows(2).any(|w| w[0] >= w[1]) || d.taps.iter().any(|t| *t >= model.layers - 1),
                format!("target layers {:?} of a model of {}", d.taps, model.layers),
            ),
            (d.block < 2, format!("a block of {} rows", d.block)),
            // `attend_block` shows a row all the others of its block.
            (d.windows.iter().flatten().any(|w| *w < d.block), format!("windows {:?} over blocks of {} rows", d.windows, d.block)),
            (model.d_model % d.conv_groups != 0, format!("{} columns in {} groups", model.d_model, d.conv_groups)),
            (d.top_k > model.vocab, format!("{} candidates of {} tokens", d.top_k, model.vocab)),
            // Its tensors count their layers on from the model's, in 16 bits.
            (d.layers > LAYER_GLOBAL as u32 - model.layers, format!("{} layers after the model's {}", d.layers, model.layers)),
        ];
        if let Some((_, what)) = wrong.into_iter().find(|(wrong, _)| *wrong) {
            return Err(bad(what));
        }
        fits("drafter: n_heads and head_dim", &[d.q_heads, d.head_dim])?;
        fits("drafter: conv_taps and conv_groups", &[d.conv_taps, d.conv_groups])?;
        fits("drafter: target_layers and dim", &[d.taps.len() as u32, model.d_model])?;
        d.kv = KvSpan::of(&d, model)?;
        Ok(d)
    }

    /// The most drafts of a pass: a mask row for each, in blocks no longer than it was trained on and in
    /// windows no longer than a step's.
    pub fn max_drafts(&self) -> u8 {
        (self.block.min(WindowLimits::MAX_ROWS) - 1) as u8
    }

    /// Rows of the fused projection: the q heads, the k heads, the v heads.
    pub fn qkv_rows(&self) -> u32 {
        self.q_rows() + self.kv_rows()
    }

    fn q_rows(&self) -> u32 {
        self.q_heads * self.head_dim
    }

    fn kv_rows(&self) -> u32 {
        2 * self.kv_heads * self.head_dim
    }

    /// Elements of a row's kernels for the two convolutions of a sublayer.
    fn kernels(&self) -> u32 {
        2 * self.conv_taps * self.conv_groups
    }

    pub(crate) fn required_tensors(&self, d_model: u32, vocab: u32, layers: u32) -> Vec<TensorReq> {
        use TensorFormat::*;
        let req = |role, layer: Option<u32>, format, shape: &[u32]| TensorReq { role, layer: layer.map(|l| l as u16), format, shape: shape.to_vec() };
        let mut out = vec![
            req(R::DflashTapProj, None, PackedInt4G256, &[d_model, self.taps.len() as u32 * d_model]),
            req(R::DflashNorms, None, RawBf16, &[2, d_model]),
            req(R::DflashSelHidden, None, RawBf16, &[self.rank, d_model]),
            req(R::DflashSelBefore, None, RawBf16, &[vocab, self.rank]),
            req(R::DflashSelAfter, None, RawBf16, &[vocab, self.rank]),
        ];
        for l in (layers..layers + self.layers).map(Some) {
            out.push(req(R::DflashLayerNorms, l, RawBf16, &[2, d_model]));
            out.push(req(R::DflashConvBase, l, RawBf16, &[2, 2, self.conv_taps, d_model]));
            out.push(req(R::DflashConvProj, l, RawBf16, &[2 * self.kernels(), d_model]));
            out.push(req(R::DflashQkv, l, PackedInt4G256, &[self.qkv_rows(), d_model]));
            out.push(req(R::DflashQkNorm, l, RawF32, &[2, self.head_dim]));
            out.push(req(R::DflashOproj, l, PackedInt4G256, &[d_model, self.q_rows()]));
            out.push(req(R::DflashW1, l, PackedInt4G256, &[self.hidden, d_model]));
            out.push(req(R::DflashW3, l, PackedInt4G256, &[self.hidden, d_model]));
            out.push(req(R::DflashW2, l, PackedInt4G256, &[d_model, self.hidden]));
        }
        out
    }

    /// Its scratch, for passes of `rows` rows and windows of `step_rows`.
    pub(crate) fn scratch(&self, d_model: u32, vocab: u32, rows: u32, step_rows: u32, mut add: impl FnMut(&str, u64)) {
        let block = |width: u32| bf16_rows(step_rows, width);
        add("dflash.taps", bf16_rows(rows, self.taps.len() as u32 * d_model));
        add("dflash.context", bf16_rows(rows, d_model));
        add("dflash.kv", bf16_rows(rows, self.kv_rows()));
        add("dflash.h", block(d_model));
        add("dflash.xn", block(d_model));
        add("dflash.kernels", block(self.kernels()));
        add("dflash.conv", block(d_model));
        add("dflash.qkv", block(self.qkv_rows()));
        add("dflash.attn", block(self.q_rows()));
        add("dflash.gate", block(self.hidden));
        add("dflash.mlp", block(self.hidden));
        add("dflash.out", block(d_model));
        add("dflash.hidden", block(self.rank));
        add("dflash.logits", step_rows as u64 * vocab as u64 * 4);
    }
}

/// Where a drafter's K and V stand in a KV row, which begins with the model's.
///
/// K15 and K16 find a layer in a row by counting layers of its own size, and take the length of a row from
/// how many of those there are. So both sizes have to divide the row, and the drafter's the part before it:
/// as the larger of the two is a multiple of the smaller, that takes no more than a few zeros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvSpan {
    pub row_bytes: u32,
    /// How many layers of the model's size, and of the drafter's, a row is long.
    pub model_layers: u32,
    pub layers: u32,
    /// The drafter's first layer, in layers of its size.
    pub first: u32,
}

impl KvSpan {
    pub(crate) fn of(d: &DflashDims, model: Model) -> Result<KvSpan, ArchError> {
        let (model_layer, layer) = (gqa_kv_row_bytes(1, model.kv_heads, model.head_dim), gqa_kv_row_bytes(1, d.kv_heads, d.head_dim));
        let unit = model_layer.max(layer);
        if unit % model_layer.min(layer) != 0 {
            return Err(ArchError::Unsupported(format!("a drafter with {layer} bytes of K and V a layer behind a model with {model_layer}")));
        }
        let first = (model.layers as u64 * model_layer as u64).next_multiple_of(layer as u64);
        let row = (first + d.layers as u64 * layer as u64).next_multiple_of(unit as u64);
        let row_bytes = u32::try_from(row).map_err(|_| ArchError::BadShape(format!("params.json: drafter: a KV row of {row} bytes")))?;
        Ok(KvSpan { row_bytes, model_layers: row_bytes / model_layer, layers: row_bytes / layer, first: first as u32 / layer })
    }
}

struct LayerW {
    /// `[2, d]`: before the attention, before the MLP.
    norms: Dev,
    /// `[2, 2, taps, d]`: around the attention, around the MLP; before and after each.
    conv_base: Dev,
    /// The same kernels as a row makes them for itself, two matrices in one.
    conv_proj: SpkWeight,
    qkv: SpkWeight,
    /// Its rows for K and V.
    kv: SpkWeight,
    /// f32 `[2, head_dim]`: of the q heads, of the k heads.
    qk_norm: Dev,
    o_proj: SpkWeight,
    w1: SpkWeight,
    w3: SpkWeight,
    w2: SpkWeight,
    window: u32,
}

struct Bufs {
    taps: Dev,
    context: Dev,
    kv: Dev,
    h: Dev,
    xn: Dev,
    kernels: Dev,
    conv: Dev,
    qkv: Dev,
    attn: Dev,
    gate: Dev,
    mlp: Dev,
    out: Dev,
    hidden: Dev,
    logits: Dev,
}

/// What the drafter shares with the model.
#[derive(Clone, Copy)]
pub(crate) struct Shared {
    pub model: Model,
    pub embed: SpkWeight,
    pub head: SpkWeight,
    pub inv_freq: Dev,
    /// Rows of the largest window.
    pub step_rows: u32,
    /// Rows of the ring that K and V stand in; 0: they stand in the arena.
    pub ring_rows: u32,
}

pub(crate) struct BoundDflash {
    dims: DflashDims,
    shared: Shared,
    tap_proj: SpkWeight,
    /// `[2, d]`: of the context, and before the head.
    norms: Dev,
    layers: Vec<LayerW>,
    sel_hidden: SpkWeight,
    sel_before: Dev,
    sel_after: Dev,
    bufs: Bufs,
    control: ControlAddrs,
}

/// The two halves of a layer.
#[derive(Clone, Copy)]
enum Half {
    Attention = 0,
    Mlp = 1,
}

impl BoundDflash {
    pub(crate) fn bind(dims: &DflashDims, shared: Shared, weights: &dyn WeightStore, scratch: &ScratchMap) -> Result<BoundDflash, ArchError> {
        let get = |role: R, layer: Option<u16>| -> Result<TensorView<'_>, ArchError> {
            weights.tensor(role, layer).map_err(|e| ArchError::MissingTensor(format!("{role:?} layer {layer:?}: {e}")))
        };
        let w = |role, layer| get(role, layer).map(|v| spk_weight(&v));
        let addr = |role, layer| get(role, layer).map(|v| v.device_addr);
        let mut layers = vec![];
        for (j, window) in dims.windows.iter().enumerate() {
            let l = Some((shared.model.layers as usize + j) as u16);
            let qkv = w(R::DflashQkv, l)?;
            layers.push(LayerW {
                norms: addr(R::DflashLayerNorms, l)?,
                conv_base: addr(R::DflashConvBase, l)?,
                conv_proj: w(R::DflashConvProj, l)?,
                qkv,
                kv: tile_rows(qkv, dims.q_rows(), dims.kv_rows())?,
                qk_norm: addr(R::DflashQkNorm, l)?,
                o_proj: w(R::DflashOproj, l)?,
                w1: w(R::DflashW1, l)?,
                w3: w(R::DflashW3, l)?,
                w2: w(R::DflashW2, l)?,
                window: window.unwrap_or(0),
            });
        }
        let s = |name: &str| scratch.get(&format!("dflash.{name}"));
        let bufs = Bufs {
            taps: s("taps")?,
            context: s("context")?,
            kv: s("kv")?,
            h: s("h")?,
            xn: s("xn")?,
            kernels: s("kernels")?,
            conv: s("conv")?,
            qkv: s("qkv")?,
            attn: s("attn")?,
            gate: s("gate")?,
            mlp: s("mlp")?,
            out: s("out")?,
            hidden: s("hidden")?,
            logits: s("logits")?,
        };
        Ok(BoundDflash {
            dims: dims.clone(),
            shared,
            tap_proj: w(R::DflashTapProj, None)?,
            norms: addr(R::DflashNorms, None)?,
            layers,
            sel_hidden: w(R::DflashSelHidden, None)?,
            sel_before: addr(R::DflashSelBefore, None)?,
            sel_after: addr(R::DflashSelAfter, None)?,
            bufs,
            control: scratch.control,
        })
    }

    /// Takes the output of the model's layer `layer`, stream 0 of the wide residual at `streams`, if it is
    /// one of the taps.
    pub(crate) fn tap(&self, layer: u32, rows: u32, streams: Dev, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (d, taps) = (self.shared.model.d_model, &self.dims.taps);
        let Some(i) = taps.iter().position(|t| *t == layer) else { return Ok(()) };
        let dst = self.bufs.taps + bf16_rows(i as u32, d);
        let a = SpkCopyRowsArgs { src: streams, dst, rows, width: d, src_stride: 3 * d, dst_stride: taps.len() as u32 * d };
        Ok(sink.launch_v3(&V3Call::CopyRows(&a))?)
    }

    /// The drafter's K and V of the rows at `at`, whose taps have been taken. Of the drafts of a window, those
    /// that are not kept have rows after the text: the next window writes over them.
    pub(crate) fn track(&self, at: SpkRowsAt, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (d, b) = (&self.dims, &self.bufs);
        self.linear(self.tap_proj, b.taps, b.context, None, at, sink)?;
        self.norm(b.context, self.norms, b.context, at.rows, sink)?;
        for (j, w) in self.layers.iter().enumerate() {
            self.linear(w.kv, b.context, b.kv, None, at, sink)?;
            // Rows of K and V alone.
            self.append(w, j, at, SpkQkvArgs { qkv: b.kv, q_heads: 0, stride: d.kv_rows(), ..Default::default() }, sink)?;
        }
        Ok(())
    }

    /// `n` drafts for the window that follows, into `ctl->window_ids[1 ..= n]`. The block stands at
    /// `ctl->position`, where the token in `window_ids[0]` belongs: K14 has moved it there.
    pub(crate) fn draft(&self, n: u8, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (d, b, c, shared) = (&self.dims, &self.bufs, &self.control, &self.shared);
        let (d_model, rows) = (shared.model.d_model, 1 + n as u32);
        if n == 0 || n > d.max_drafts() || rows > shared.step_rows {
            return Err(ArchError::Unsupported(format!("{n} drafts (at most {})", d.max_drafts().min(shared.step_rows as u8 - 1))));
        }
        let at = SpkRowsAt { ctl: c.ctl, slot: c.slot, rows, from_ctl: 1, ..Default::default() };
        let embed = SpkEmbedPackedArgs { table: shared.embed, ctl: c.ctl, streams: b.h, rows, branches: 1, fill_from: 1, fill: d.mask, ..Default::default() };
        sink.launch_v3(&V3Call::EmbedPacked(&embed))?;
        for (j, w) in self.layers.iter().enumerate() {
            self.enter(w, Half::Attention, rows, sink)?;
            self.linear(w.qkv, b.conv, b.qkv, None, at, sink)?;
            self.append(w, j, at, SpkQkvArgs { qkv: b.qkv, q_heads: d.q_heads, stride: d.qkv_rows(), ..Default::default() }, sink)?;
            let args = SpkAttendBlockArgs {
                at,
                q: b.qkv,
                out: b.attn,
                stride: d.qkv_rows(),
                window: w.window,
                layer: self.dims.kv.first + j as u32,
                layers: self.dims.kv.layers,
                q_heads: d.q_heads,
                kv_heads: d.kv_heads,
                head_dim: d.head_dim,
                reserved: 0,
            };
            let in_ring = SpkInRing { args, ring_rows: shared.ring_rows, reserved: 0 };
            sink.launch_v3(&if shared.ring_rows == 0 { V3Call::AttendBlock(&args) } else { V3Call::BlockInRing(&in_ring) })?;
            self.linear(w.o_proj, b.attn, b.out, None, at, sink)?;
            self.leave(w, Half::Attention, rows, sink)?;

            self.enter(w, Half::Mlp, rows, sink)?;
            self.linear(w.w1, b.conv, b.gate, None, at, sink)?;
            self.linear(w.w3, b.conv, b.mlp, Some(b.gate), at, sink)?;
            self.linear(w.w2, b.mlp, b.out, None, at, sink)?;
            self.leave(w, Half::Mlp, rows, sink)?;
        }
        // Row 0 is the last token's: the others say what comes in their places.
        let drafts = SpkRowsAt { rows: n as u32, ..at };
        self.norm(b.h + bf16_rows(1, d_model), self.norms + bf16_rows(1, d_model), b.out, n as u32, sink)?;
        self.linear(self.sel_hidden, b.out, b.hidden, None, drafts, sink)?;
        // Without the control block: a draft that is no number's largest is a draft that will be refused, and
        // not a fault of the step.
        let head =
            SpkHeadArgs { head: shared.head, x: b.out, logits: b.logits, ops: SPK_HEAD_FULL, rows: n as u32, row_sel: SPK_ROWS_ALL, ..Default::default() };
        sink.launch(&KernelCall::HeadScreen(&head))?;
        let select = SpkSelectDraftsArgs {
            ctl: c.ctl,
            logits: b.logits,
            hidden: b.hidden,
            before: self.sel_before,
            after: self.sel_after,
            rows: n as u32,
            vocab: shared.model.vocab,
            rank: d.rank,
            top_k: d.top_k,
        };
        Ok(sink.launch_v3(&V3Call::SelectDrafts(&select))?)
    }

    /// Before a sublayer: the norm of the residual rows, the kernels that each row makes of it, and the first
    /// convolution, into `conv`.
    fn enter(&self, w: &LayerW, half: Half, rows: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, d_model, kernels) = (&self.bufs, self.shared.model.d_model, self.dims.kernels());
        self.norm(b.h, w.norms + bf16_rows(half as u32, d_model), b.xn, rows, sink)?;
        let proj =
            SpkWeight { dev: w.conv_proj.dev + bf16_rows(half as u32 * kernels, d_model), bytes: bf16_rows(kernels, d_model), n: kernels, ..w.conv_proj };
        self.linear(proj, b.xn, b.kernels, None, SpkRowsAt { rows, from_ctl: 1, ..Default::default() }, sink)?;
        self.conv(w, half, false, b.xn, rows, sink)
    }

    /// After it: the second convolution, and the sum with the residual rows.
    fn leave(&self, w: &LayerW, half: Half, rows: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.conv(w, half, true, self.bufs.out, rows, sink)
    }

    fn conv(&self, w: &LayerW, half: Half, after: bool, x: Dev, rows: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (b, d, d_model) = (&self.bufs, &self.dims, self.shared.model.d_model);
        let a = SpkGroupedConvArgs {
            x,
            dynamic: b.kernels + if after { 2 * (d.conv_taps * d.conv_groups) as u64 } else { 0 },
            base: w.conv_base + bf16_rows((2 * half as u32 + after as u32) * d.conv_taps, d_model),
            add: if after { b.h } else { 0 },
            out: if after { b.h } else { b.conv },
            rows,
            taps: d.conv_taps,
            d_model,
            groups: d.conv_groups,
            dyn_stride: d.kernels(),
            reserved: 0,
        };
        Ok(sink.launch_v3(&V3Call::GroupedConv(&a))?)
    }

    /// K15 of the drafter's layer `j`: norms, rotation, and K and V into the slot. `rows` says where the rows
    /// are and how many q heads they begin with.
    fn append(&self, w: &LayerW, j: usize, at: SpkRowsAt, rows: SpkQkvArgs, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (d, ring_rows) = (&self.dims, self.shared.ring_rows);
        let args = SpkQkvArgs {
            at,
            inv_freq: self.shared.inv_freq,
            q_weight: w.qk_norm,
            k_weight: w.qk_norm + 4 * d.head_dim as u64,
            eps: d.eps,
            q_scale: 1.0,
            ops: SPK_V3_QKV_NORM | SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND,
            layer: self.dims.kv.first + j as u32,
            layers: self.dims.kv.layers,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            elem: ELEM,
            ..rows
        };
        let in_ring = SpkInRing { args, ring_rows, reserved: 0 };
        Ok(sink.launch_v3(&if ring_rows == 0 { V3Call::Qkv(&args) } else { V3Call::QkvInRing(&in_ring) })?)
    }

    /// K03 (K04 for the rows of a prompt); with `gate`, the second half of a SwiGLU.
    fn linear(&self, w: SpkWeight, x: Dev, y: Dev, gate: Option<Dev>, at: SpkRowsAt, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let epilogue = if gate.is_some() { SPK_EPI_SWIGLU_BF16 } else { SPK_EPI_NONE };
        let a = SpkLinearArgs { w, x, y, add: gate.unwrap_or(0), epilogue, rows: at.rows, row_sel: SPK_ROWS_ALL, ksplit: 1, ..Default::default() };
        sink.launch(&if at.from_ctl == 0 { KernelCall::LinearPrefill(&a) } else { KernelCall::LinearDecode(&a) })?;
        Ok(())
    }

    /// K02 on plain rows: `out = rms_norm(x) · weight`.
    fn norm(&self, x: Dev, weight: Dev, out: Dev, rows: u32, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (eps, d_model) = (self.dims.eps, self.shared.model.d_model);
        let a = SpkResidNormArgs { plain_in: x, weight_a: weight, out_a: out, eps, ops: SPK_RN_PLAIN, rows, d_model, ..Default::default() };
        sink.launch(&KernelCall::ResidNorm(&a))?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use sparkplug_core::layouts::packed_int4::tile_stride;

    /// Muse-Glimmer-1.5-30B's.
    const MODEL: Model = Model { d_model: 6656, vocab: 202_048, layers: 52, kv_heads: 2, head_dim: 128 };

    /// The released drafter's.
    pub(crate) fn released() -> Value {
        json!({
            "kind": "dflash2", "n_layers": 5, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "hidden_dim": 19968, "norm_eps": 1e-5,
            "layer_windows": [2048, 2048, 2048, 2048, 2048], "target_layers": [1, 13, 25, 37, 49], "mask_token_id": 201818, "block_size": 16,
            "conv_taps": 2, "conv_groups": 416, "selector": {"rank": 256, "top_k": 16},
        })
    }

    #[test]
    fn the_released_drafter_stands_behind_the_model_in_a_kv_row() {
        let d = DflashDims::from_params(&released(), MODEL).unwrap();
        assert_eq!((d.max_drafts(), d.qkv_rows(), d.kernels()), (7, 6144, 1664));
        // 13,312 elements of the model's, 5 · 2,048 of the drafter's, and no zeros between.
        assert_eq!(d.kv, KvSpan { row_bytes: 53_248 + 20_480, model_layers: 72, layers: 18, first: 13 });
        assert_eq!(d.required_tensors(6656, 202_048, 52).len(), 50);
    }

    /// Whichever of the two has the larger layer: every part begins where K15 and K16 can say it does.
    #[test]
    fn a_kv_row_is_a_whole_number_of_layers_of_either_size() {
        let d = DflashDims::from_params(&released(), MODEL).unwrap();
        for (layers, own_heads, own_layers, heads, want) in [
            // 5 layers of 256 bytes, then 2 of 512 after 256 of nothing.
            (5, 2, 2, 4, KvSpan { row_bytes: 2560, model_layers: 10, layers: 5, first: 3 }),
            (4, 2, 2, 4, KvSpan { row_bytes: 2048, model_layers: 8, layers: 4, first: 2 }),
            // 3 layers of 1,024, then 3 of 256, and 256 of nothing.
            (3, 8, 3, 2, KvSpan { row_bytes: 4096, model_layers: 4, layers: 16, first: 12 }),
        ] {
            let model = Model { layers, kv_heads: own_heads, head_dim: 32, ..MODEL };
            let d = DflashDims { layers: own_layers, kv_heads: heads, head_dim: 32, ..d.clone() };
            let span = KvSpan::of(&d, model).unwrap();
            assert_eq!(span, want);
            assert_eq!(gqa_kv_row_bytes(span.model_layers, own_heads, 32), span.row_bytes);
            assert_eq!(gqa_kv_row_bytes(span.layers, heads, 32), span.row_bytes);
            assert!(gqa_kv_row_bytes(span.first, heads, 32) >= gqa_kv_row_bytes(layers, own_heads, 32) && span.first + own_layers <= span.layers);
        }
        let three = DflashDims { kv_heads: 3, ..d };
        assert!(KvSpan::of(&three, MODEL).unwrap_err().to_string().contains("1536 bytes of K and V a layer behind a model with 1024"));
    }

    /// The bytes that docs/MUSE_W7.md §4.5 counts for a step: a launch reads its matrix once for all rows.
    #[test]
    fn a_step_of_the_released_drafter_reads_two_gigabytes() {
        let d = DflashDims::from_params(&released(), MODEL).unwrap();
        let packed = |n: u32, k: u32| n as u64 / 16 * tile_stride(k as u64);
        // The head is the model's.
        let (mut draft, mut track) = (packed(MODEL.vocab, MODEL.d_model), 0);
        for t in d.required_tensors(MODEL.d_model, MODEL.vocab, MODEL.layers) {
            let elements: u64 = t.shape.iter().map(|n| *n as u64).product();
            let bytes = match t.format {
                TensorFormat::PackedInt4G256 => packed(t.shape[0], t.shape[1]),
                TensorFormat::RawF32 => 4 * elements,
                _ => 2 * elements,
            };
            let (drafts, tracks) = match t.role {
                R::DflashTapProj => (0, bytes),
                R::DflashNorms => (bytes / 2, bytes / 2),
                // The rows of K and V are the last third.
                R::DflashQkv => (bytes, bytes / 3),
                R::DflashQkNorm => (bytes, bytes),
                // Looked up, a row for each token in question.
                R::DflashSelBefore | R::DflashSelAfter => (0, 0),
                _ => (bytes, 0),
            };
            (draft, track) = (draft + drafts, track + tracks);
        }
        assert_eq!((draft, track), (2_122_703_360, 149_379_072));
    }

    #[test]
    fn what_the_program_does_not_know_is_refused_by_name() {
        for (key, value, says) in [
            ("kind", json!("eagle3"), "eagle3"),
            ("input_scale", json!(2.0), "`input_scale` is not known"),
            ("selector", json!({"rank": 256, "top_k": 16, "temperature": 1.0}), "`temperature` is not known"),
            ("selector", Value::Null, "rank is null"),
            ("n_layers", json!(0), "n_layers is 0"),
            ("n_layers", json!(4), "5 windows for 4 layers"),
            ("n_kv_heads", json!(5), "32 q heads over 5 KV heads"),
            ("head_dim", json!(64), "heads of 64, the model's are of 128"),
            ("layer_windows", json!([0, 1, 1, 1, 1]), "layer_windows holds 0"),
            ("target_layers", json!([1, 13, 51]), "target layers [1, 13, 51] of a model of 52"),
            ("target_layers", json!([]), "target layers []"),
            ("target_layers", json!([1, 13, u32::MAX]), "target layers [1, 13, 4294967295] of a model of 52"),
            ("mask_token_id", json!(202048), "mask_token_id is 202048"),
            ("block_size", json!(1), "a block of 1 rows"),
            ("block_size", json!(4096), "over blocks of 4096 rows"),
            ("conv_groups", json!(100), "6656 columns in 100 groups"),
            ("norm_eps", json!(0.0), "norm_eps is 0.0"),
            // In FP32 they are infinite and zero.
            ("norm_eps", json!(1e300), "norm_eps is 1e+300"),
            ("norm_eps", json!(1e-60), "norm_eps is 1e-60"),
        ] {
            let mut v = released();
            v[key] = value;
            let m = DflashDims::from_params(&v, MODEL).unwrap_err().to_string();
            assert!(m.contains(says), "{says}: {m}");
        }
    }

    /// Rows, widths and the bytes of a KV row are counted in 32 bits, and layers in 16.
    #[test]
    fn sizes_that_cannot_be_counted_are_refused() {
        let read = |model: Model, edits: &[(&str, Value)]| {
            let mut v = released();
            edits.iter().for_each(|(key, value)| v[*key] = value.clone());
            DflashDims::from_params(&v, model).map_err(|e| e.to_string())
        };
        let layers = |n: usize| [("n_layers", json!(n)), ("layer_windows", json!(vec![2048; n]))];
        let [n, windows] = layers(65_483);
        assert_eq!(read(MODEL, &[n.clone(), windows.clone()]).unwrap().layers, 65_483);
        for (model, edits, says) in [
            (MODEL, layers(65_484).to_vec(), "65484 layers after the model's 52"),
            (MODEL, vec![("n_heads", json!(1 << 30))], "n_heads and head_dim [1073741824, 128]"),
            (MODEL, vec![("conv_taps", json!(1 << 25))], "conv_taps and conv_groups [33554432, 416]"),
            (Model { d_model: 1 << 29, ..MODEL }, vec![("conv_groups", json!(256))], "target_layers and dim [5, 536870912]"),
            (MODEL, vec![n, windows, ("n_heads", json!(256)), ("n_kv_heads", json!(256))], "a KV row of 8583118848 bytes"),
        ] {
            let said = read(model, &edits);
            assert!(matches!(&said, Err(e) if e.contains(says)), "{says}: {said:?}");
        }
    }
}

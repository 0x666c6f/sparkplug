//! Qwen4 MoE's text model as a program over kernel families: the formulas of this module's reference
//! as launches of `sparkplug_core::backend_v3`, with K14 to sample. It runs the release's own weights,
//! the recipe `fp8`.
//!
//! ```text
//! rows of the n-gram table, by the token ids alone               K18 ngram_rows
//! h = [embed[id]; B]                                             K01 with streams
//! before the block of the n-gram layer:
//!   e = table[rows];  k, v = W · e;  h += features(k, v, h)      K18 gather, K03, K18 ngram_mix
//! per block, for its mixer and for its MoE:
//!   h_b += g_b · y;  n = norm(h)                                 K18 stream_mix: y and g of the last sublayer
//!   low, g = W_in · n;  x = Σ_b σ(W_out · low) ⊙ n_b             K03 with the epilogues of a mix
//!   DeltaNet    u = W · x;  o = recurrence(u, x);  y = W_o · o   K03, K17, K03
//!   attention   qkv = W · x;  qk = W_i · x                       K03, K03
//!               norm and turn q and k;  K, V → slot              K15 with a norm
//!               groups = index(qk);  o = attend(qkv, groups)     K18 group_index, K16 over groups
//!               y = W_o · o                                      K03
//!   MoE         ids, w = route(x);  s = shared(x)                K18 route, K03 with SwiGLU, K03
//!               y = w_s · s + Σ w · expert(x)                    K18 experts
//! h_b += g_b · y;  x = the last mix of h;  logits = head · x     K18, K03, K03, K13
//! ```
//!
//! **Rows.** Between launches, and in a slot, rows are FP32 or BF16 ([`Qwen4Arch::with_rows`]). In FP32
//! the reference backend computes what the reference model does, bit for bit; that is what the program
//! is checked by. BF16 is what a device would hold: half the state, and sums in FP32.
//!
//! **State.** The attention blocks' K and V are packed into one KV row per position, and their index
//! keys into one row per group, as the dense program packs its layers. A ring entry holds everything a
//! token overwrites ([`Ring`]): 64.5 MB a token in the released model with BF16 rows, nearly all of it
//! the FP32 matrices of 30 DeltaNets.
//!
//! **Windows.** The draft layer is not part of the program. A window can hold tokens the host drafted
//! ([`Qwen4Arch::with_window`]), for a ring entry a row.
use sparkplug_core::arch::*;
use sparkplug_core::backend::*;
use sparkplug_core::backend_v3::*;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId};
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::weights::{TensorFormat, TensorRole as R, WeightStore};

use super::math::Rotation;
use super::{Artifact, Config, Gate, MixerKind, NgramDims};
use crate::check_tensors;
use crate::dense::MAX_CONTEXT_CAP;
use crate::hybrid::spk_weight;

/// The operations the program launches. A backend that lacks one runs none.
const OPS: [V3Op; 16] = [
    V3Op::NgramRows,
    V3Op::EmbedStreams,
    V3Op::NgramGather,
    V3Op::NgramMix,
    V3Op::StreamMix,
    V3Op::LinearMixIn,
    V3Op::LinearMixOut,
    V3Op::Linear,
    V3Op::GatedDelta,
    V3Op::QkvAppend,
    V3Op::GroupIndex,
    V3Op::AttendGroups,
    V3Op::Route,
    V3Op::LinearSwiGlu,
    V3Op::Experts,
    V3Op::Head,
];

/// Qwen4 MoE as an architecture the engine runs.
#[derive(Debug, Clone)]
pub struct Qwen4Arch {
    id: ArchId,
    spec: ArchSpec,
    pub config: Config,
    rows: Elem,
    window: WindowLimits,
}

impl Qwen4Arch {
    /// The architecture of an artifact that has every tensor it needs.
    pub fn from_store(store: &dyn WeightStore) -> Result<Qwen4Arch, ArchError> {
        let config = Artifact::open(store)?.config;
        if store.recipe() != RecipeId::FP8 {
            let why = "the program runs the release's own weights (recipe fp8); convert the checkpoint again without --recipe";
            return Err(ArchError::Unsupported(format!("{} in {}: {why}", config.arch.name(), store.recipe().name())));
        }
        // The table the kernels rotate by is the one the parameters describe. One unit in the last place
        // is let through, as `RopeParams::check_table` does.
        if let Ok(t) = store.tensor(R::RopeInvFreq, None) {
            let (a, stored) = (&config.attention, f32_slice(t.host));
            let turning = Rotation::new(a.rope_theta, a.rotary_dim);
            let mut want = turning.frequencies().iter().copied().chain(std::iter::repeat(0.0)).take(a.head_dim / 2);
            let same = |s: &f32| want.next().is_some_and(|w| s.to_bits().abs_diff(w.to_bits()) <= 1);
            if !stored.iter().all(same) {
                return Err(ArchError::BadShape("ROPE_INV_FREQ is not the table of the artifact's own parameters; convert the checkpoint again".into()));
            }
        }
        let arch = Qwen4Arch::from_config(config)?;
        check_tensors(&arch, store)?;
        Ok(arch)
    }

    /// The architecture these parameters describe, with FP32 rows and room for windows of one token.
    pub fn from_config(config: Config) -> Result<Qwen4Arch, ArchError> {
        // What the arguments of a launch and the rows of a slot can say.
        let (a, i, n) = (&config.attention, &config.attention.index, config.ngram.as_ref());
        let limits = [
            (a.head_dim % 2 != 0 || i.dim % 2 != 0 || i.dim > a.head_dim, "heads of odd widths, or an index wider than the attention"),
            (config.sparse_blocks() * i.dim * 2 % i.group != 0, "index keys that are not whole bytes a token"),
            (n.is_some_and(|n| n.max_n > SPK_V3_NGRAM_MAX_N || n.head_rows.len() > SPK_V3_NGRAM_MAX_HEADS), "n-grams that long, or that many hashes"),
        ];
        if let Some((_, what)) = limits.iter().find(|(over, _)| *over) {
            return Err(ArchError::Unsupported(format!("{}: the kernels do not have {what}", config.arch.name())));
        }
        let spec = ArchSpec {
            name: config.arch.name(),
            vocab_size: config.vocab as u32,
            d_model: config.dim as u32,
            n_blocks: config.mixers.len() as u16,
            max_context: config.max_position.min(MAX_CONTEXT_CAP as usize) as u32,
            max_k: 0,
            max_window_k: 0,
            // The model has no token for the start of a text: only ends of texts come before one.
            bos: config.bos.unwrap_or(config.eos[0]),
            eos: config.eos[0],
            // Its chat format is not one this engine renders.
            dialect: ChatDialect::Raw,
        };
        Ok(Qwen4Arch { id: config.arch, spec, config, rows: Elem::F32, window: WindowLimits::with_ring(0, 2)? })
    }

    /// The same program with rows of another format, between launches and in a slot.
    pub fn with_rows(self, rows: Elem) -> Qwen4Arch {
        Qwen4Arch { rows, ..self }
    }

    /// The same program with room for windows of host-drafted tokens (`engine::HostDrafter`).
    pub fn with_window(mut self, window: WindowLimits) -> Qwen4Arch {
        self.spec.max_window_k = window.max_k;
        Qwen4Arch { window, ..self }
    }

    fn bind_program(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<BoundQwen4, ArchError> {
        if recipe != weights.recipe() {
            return Err(ArchError::Unsupported(format!("binding recipe {} to an artifact of recipe {}", recipe.name(), weights.recipe().name())));
        }
        check_tensors(self, weights)?;
        let (c, e) = (&self.config, self.rows);
        let w = |role: R, layer: Option<u16>| -> Result<SpkWeight, ArchError> {
            weights.tensor(role, layer).map(|t| spk_weight(&t)).map_err(|e| ArchError::MissingTensor(format!("{role:?} layer {layer:?}: {e}")))
        };
        let at = |role, layer| w(role, layer).map(|w| w.dev);
        let mix = |[norm, mix_in, mix_out]: [R; 3], layer| -> Result<MixW, ArchError> {
            Ok(MixW { norm: at(norm, layer)?, mix_in: w(mix_in, layer)?, mix_out: w(mix_out, layer)? })
        };
        let ring = Ring::of(c, e);
        let mut blocks = vec![];
        for (b, state) in ring.blocks.iter().enumerate() {
            let l = Some(b as u16);
            blocks.push(BlockW {
                mixer_mix: mix([R::ResidMixerNorm, R::ResidMixerMixIn, R::ResidMixerMixOut], l)?,
                mixer: match *state {
                    BlockState::DeltaNet { state, window } => MixerW::DeltaNet {
                        input: w(R::GdpWqkvGate, l)?,
                        decay_beta: at(R::GdpDecayBeta, l)?,
                        conv: at(R::GdpConv, l)?,
                        decay: at(R::GdpDecayParams, l)?,
                        norm: at(R::GdpOnorm, l)?,
                        output: w(R::GdpOproj, l)?,
                        state,
                        window,
                    },
                    BlockState::Sparse { layer, open } => MixerW::Sparse {
                        input: w(R::AttnQkv, l)?,
                        norm: at(R::AttnQkNorm, l)?,
                        index: w(R::AttnIdxQk, l)?,
                        index_norm: at(R::AttnIdxNorm, l)?,
                        output: w(R::AttnOproj, l)?,
                        layer,
                        open,
                    },
                },
                moe_mix: mix([R::ResidFfnNorm, R::ResidFfnMixIn, R::ResidFfnMixOut], l)?,
                gate: w(R::MoeGate, l)?,
                shared_in: w(R::MoeSharedW1, l)?,
                shared_out: w(R::MoeSharedW2, l)?,
                experts: w(R::MoeExperts, l)?,
            });
        }
        let ngram = c.ngram.as_ref().map(|n| -> Result<NgramW, ArchError> {
            let l = Some(n.block as u16);
            Ok(NgramW { proj: w(R::NgramProj, l)?, norms: at(R::NgramNorms, l)?, conv: at(R::NgramConv, l)?, table: w(R::NgramTable, l)? })
        });
        let s = |name: &str| scratch.get(name);
        let step_rows = scratch.buffers.get("logits").map_or(0, |b| (b.bytes / (c.vocab as u64 * 4)) as u32);
        Ok(BoundQwen4 {
            w: Widths::of(c),
            config: c.clone(),
            rows: e,
            window: self.window,
            embed: w(R::EmbedTok, None)?,
            head: w(R::HeadInt4, None)?,
            inv_freq: at(R::RopeInvFreq, None)?,
            last: mix([R::FinalNorm, R::FinalMixIn, R::FinalMixOut], None)?,
            blocks,
            ngram: ngram.transpose()?,
            ring,
            bufs: Bufs {
                streams: s("streams")?,
                normed: s("normed")?,
                low: s("low")?,
                x: s("x")?,
                wide: s("wide")?,
                index: s("index")?,
                groups: s("groups")?,
                mixed: s("mixed")?,
                out: s("out")?,
                route_ids: s("route_ids")?,
                route_weights: s("route_weights")?,
                shared_hidden: s("shared_hidden")?,
                shared: s("shared")?,
                ngram_rows: s("ngram_rows")?,
                ngram_embed: s("ngram_embed")?,
                readout: s("readout")?,
                logits: s("logits")?,
                sampled: s("sampled")?,
                step_rows,
            },
            control: scratch.control,
        })
    }
}

impl ModelArch for Qwen4Arch {
    fn id(&self) -> ArchId {
        self.id
    }

    fn spec(&self) -> &ArchSpec {
        &self.spec
    }

    /// Every tensor of the recipe, those of the draft layer too: they are in an artifact of this model,
    /// or it is not whole.
    fn required_tensors(&self, _recipe: RecipeId) -> Vec<TensorReq> {
        use TensorFormat::*;
        let (c, w) = (&self.config, Widths::of(&self.config));
        let (d, rank, streams) = (w.d, c.rank as u32, w.streams);
        let last = [R::FinalNorm, R::FinalMixIn, R::FinalMixOut];
        let mut all = Needs { rank, streams, list: vec![] };
        all.one(R::EmbedTok, None, RawBf16, &[w.vocab, d]);
        all.one(R::HeadInt4, None, RawBf16, &[w.vocab, d]);
        all.one(R::RopeInvFreq, None, RawF32, &[w.head_dim / 2]);
        all.mix(last, None, 0);
        // The draft layer is a sparse-attention block after the last, between two matrices and a mix.
        let draft = c.draft.then_some(MixerKind::SparseAttention);
        for (l, mixer) in c.mixers.iter().copied().chain(draft).enumerate() {
            let l = Some(l as u16);
            all.mix([R::ResidMixerNorm, R::ResidMixerMixIn, R::ResidMixerMixOut], l, w.branches);
            match mixer {
                MixerKind::DeltaNet => {
                    all.one(R::GdpWqkvGate, l, RawBf16, &[w.channels + w.values, d]);
                    all.one(R::GdpDecayBeta, l, RawBf16, &[2 * w.value_heads, d]);
                    all.one(R::GdpConv, l, RawBf16, &[w.channels, c.delta_net.conv as u32]);
                    all.one(R::GdpDecayParams, l, RawBf16, &[2, w.value_heads]);
                    all.one(R::GdpOnorm, l, RawBf16, &[c.delta_net.value_dim as u32]);
                    all.one(R::GdpOproj, l, RawBf16, &[d, w.values]);
                }
                MixerKind::SparseAttention => {
                    all.one(R::AttnQkv, l, RawBf16, &[w.qkv, d]);
                    all.one(R::AttnQkNorm, l, RawF32, &[2, w.head_dim]);
                    all.one(R::AttnIdxQk, l, RawBf16, &[w.index, d]);
                    all.one(R::AttnIdxNorm, l, RawF32, &[2, c.attention.index.dim as u32]);
                    all.one(R::AttnOproj, l, RawBf16, &[d, w.queries]);
                }
            }
            all.mix([R::ResidFfnNorm, R::ResidFfnMixIn, R::ResidFfnMixOut], l, w.branches);
            all.one(R::MoeGate, l, RawBf16, &[c.moe.experts as u32 + 1, d]);
            all.one(R::MoeSharedW1, l, RawBf16, &[2 * w.shared_hidden, d]);
            all.one(R::MoeSharedW2, l, RawBf16, &[d, w.shared_hidden]);
            all.one(R::MoeExperts, l, Fp8B128, &[c.moe.experts as u32, c.moe.hidden as u32, d]);
        }
        if let Some(n) = &c.ngram {
            let l = Some(n.block as u16);
            all.one(R::NgramProj, l, RawBf16, &[streams + d, n.embed_dim as u32]);
            all.one(R::NgramNorms, l, RawF32, &[3, streams]);
            all.one(R::NgramConv, l, RawBf16, &[streams, n.conv as u32]);
            all.one(R::NgramTable, l, RawE4M3, &[n.table_rows as u32, n.head_dim() as u32]);
        }
        if c.draft {
            let l = Some(c.mixers.len() as u16);
            all.one(R::DraftProj, l, RawBf16, &[2 * d, d]);
            all.one(R::DraftNorms, l, RawF32, &[d + streams]);
            all.mix(last, l, 0);
        }
        all.list
    }

    fn state_geometry(&self) -> StateGeometry {
        let (c, a, bytes) = (&self.config, &self.config.attention, self.rows.bytes() as usize);
        let layers = c.sparse_blocks();
        StateGeometry {
            kv_layers: 1,
            kv_row_bytes: (layers * 2 * a.kv_heads * a.head_dim * bytes) as u32,
            index_key_bytes: (layers * a.index.dim * bytes / a.index.group) as u32,
            recurrent_bytes: Ring::of(c, self.rows).bytes,
            checkpoint_grid: 64,
            ring_entries: self.window.ring_entries,
        }
    }

    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan {
        let (c, w) = (&self.config, Widths::of(&self.config));
        let step_rows = limits.max_step_rows.clamp(1, self.window.rows());
        let rows = limits.max_prefill_rows.max(step_rows);
        let (heads, embed) = c.ngram.as_ref().map_or((0, 0), |n| (n.head_rows.len() as u32, n.embed_dim as u32));
        let of = |rows: u32, elements: u32, bytes: u64| rows as u64 * elements as u64 * bytes;
        let row = |elements: u32| of(rows, elements, self.rows.bytes());
        let buffers = [
            ("streams", row(w.streams)),
            ("normed", row(w.streams)),
            ("low", row(w.low)),
            ("x", row(w.d)),
            ("wide", row((w.channels + w.values).max(w.qkv).max(w.streams + w.d))),
            ("index", row(w.index)),
            ("groups", of(rows, w.group_cap, 4)),
            ("mixed", row(w.values.max(w.queries))),
            ("out", row(w.d)),
            ("route_ids", of(rows, c.moe.top_k as u32, 4)),
            ("route_weights", of(rows, c.moe.top_k as u32 + 1, 4)),
            ("shared_hidden", row(w.shared_hidden)),
            ("shared", row(w.d)),
            ("ngram_rows", of(rows, heads, 8)),
            ("ngram_embed", row(embed)),
            ("readout", of(step_rows, w.d, self.rows.bytes())),
            ("logits", of(step_rows, w.vocab, 4)),
            ("sampled", of(step_rows.max(8), 1, 4)),
        ];
        ScratchPlan { buffers: buffers.into_iter().map(|(name, bytes)| (name.to_string(), bytes.max(16))).collect() }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        Ok(Box::new(self.bind_program(weights, scratch, recipe)?))
    }

    /// Its attention is of the families K15 and K16.
    fn needs_dense_kernels(&self) -> bool {
        true
    }
}

/// The tensors a program asks for.
struct Needs {
    rank: u32,
    streams: u32,
    list: Vec<TensorReq>,
}

impl Needs {
    fn one(&mut self, role: R, layer: Option<u16>, format: TensorFormat, shape: &[u32]) {
        self.list.push(TensorReq { role, layer, format, shape: shape.to_vec() });
    }

    /// A mix of the streams; `gains` rows follow its low rank.
    fn mix(&mut self, [norm, mix_in, mix_out]: [R; 3], layer: Option<u16>, gains: u32) {
        let (rank, streams) = (self.rank, self.streams);
        self.one(norm, layer, TensorFormat::RawF32, &[streams]);
        self.one(mix_in, layer, TensorFormat::RawBf16, &[rank + gains, streams]);
        self.one(mix_out, layer, TensorFormat::RawBf16, &[streams, rank]);
    }
}

/// Elements of a row, by what it holds.
#[derive(Debug, Clone, Copy)]
struct Widths {
    vocab: u32,
    d: u32,
    branches: u32,
    /// All streams.
    streams: u32,
    /// The first product of a mix: the low rank, then the gains.
    low: u32,
    /// q, k and v of a DeltaNet.
    channels: u32,
    /// Its v, its gate, or its output.
    values: u32,
    value_heads: u32,
    head_dim: u32,
    /// The q heads of the attention, its gate, or its output.
    queries: u32,
    /// Its q, k, v and gate.
    qkv: u32,
    /// The q heads of the index, and k.
    index: u32,
    /// The groups a query attends to at most.
    group_cap: u32,
    shared_hidden: u32,
}

impl Widths {
    fn of(c: &Config) -> Widths {
        let (n, a, i) = (&c.delta_net, &c.attention, &c.attention.index);
        let (values, queries) = (n.value_heads * n.value_dim, a.q_heads * a.head_dim);
        Widths {
            vocab: c.vocab as u32,
            d: c.dim as u32,
            branches: c.branches as u32,
            streams: (c.branches * c.dim) as u32,
            low: (c.rank + c.branches) as u32,
            channels: (2 * n.key_heads * n.key_dim + values) as u32,
            values: values as u32,
            value_heads: n.value_heads as u32,
            head_dim: a.head_dim as u32,
            queries: queries as u32,
            qkv: (2 * queries + 2 * a.kv_heads * a.head_dim) as u32,
            index: ((i.heads + 1) * i.dim) as u32,
            group_cap: (i.budget / i.group) as u32,
            shared_hidden: c.moe.shared_hidden as u32,
        }
    }
}

/// Where the parts of a ring entry begin, in bytes: first the matrices of the DeltaNets, in f32; then
/// the windows of their convolutions and the unfinished groups of the attention blocks, block by
/// block; the window of the n-gram layer; and the tokens before the next one.
#[derive(Debug, Clone)]
struct Ring {
    blocks: Vec<BlockState>,
    ngram_window: u64,
    context: u64,
    /// Whole lines of 64 bytes: entries and checkpoints lie one after another.
    bytes: u64,
}

#[derive(Debug, Clone, Copy)]
enum BlockState {
    DeltaNet {
        state: u64,
        window: u64,
    },
    /// `layer` counts the attention blocks.
    Sparse {
        layer: u32,
        open: u64,
    },
}

impl Ring {
    fn of(c: &Config, rows: Elem) -> Ring {
        let (n, i, w, e) = (&c.delta_net, &c.attention.index, Widths::of(c), rows.bytes());
        let matrices = w.values as u64 * n.key_dim as u64 * 4;
        let (window, open) = (w.channels as u64 * (n.conv as u64 - 1) * e, (i.group as u64 - 1) * i.dim as u64 * e);
        let deltas = c.mixers.iter().filter(|m| **m == MixerKind::DeltaNet).count() as u64;
        let (mut delta, mut layer, mut at) = (0, 0, deltas * matrices);
        let blocks = c.mixers.iter().map(|m| match m {
            MixerKind::DeltaNet => {
                (delta, at) = (delta + 1, at + window);
                BlockState::DeltaNet { state: (delta - 1) * matrices, window: at - window }
            }
            MixerKind::SparseAttention => {
                (layer, at) = (layer + 1, at + open);
                BlockState::Sparse { layer: layer - 1, open: at - open }
            }
        });
        let blocks = blocks.collect();
        let (held, before) = c.ngram.as_ref().map_or((0, 0), |n| ((n.conv - 1) * n.max_n, n.max_n - 1));
        let context = at + held as u64 * w.streams as u64 * e;
        Ring { blocks, ngram_window: at, context, bytes: (context + 4 * before as u64).next_multiple_of(64) }
    }
}

/// The weights of a mix of the streams.
struct MixW {
    norm: Dev,
    /// The low rank, then the gains, if the mix has any.
    mix_in: SpkWeight,
    mix_out: SpkWeight,
}

enum MixerW {
    DeltaNet { input: SpkWeight, decay_beta: Dev, conv: Dev, decay: Dev, norm: Dev, output: SpkWeight, state: u64, window: u64 },
    Sparse { input: SpkWeight, norm: Dev, index: SpkWeight, index_norm: Dev, output: SpkWeight, layer: u32, open: u64 },
}

struct BlockW {
    mixer_mix: MixW,
    mixer: MixerW,
    moe_mix: MixW,
    gate: SpkWeight,
    shared_in: SpkWeight,
    shared_out: SpkWeight,
    experts: SpkWeight,
}

struct NgramW {
    proj: SpkWeight,
    norms: Dev,
    conv: Dev,
    table: SpkWeight,
}

struct Bufs {
    streams: Dev,
    /// The normalised streams that a mix reads.
    normed: Dev,
    /// Its low rank and its gains, which the write of the sublayer's output needs.
    low: Dev,
    /// The input of a sublayer.
    x: Dev,
    /// The product of a mixer's input matrix, or the keys and the value of the n-gram layer.
    wide: Dev,
    index: Dev,
    groups: Dev,
    /// A mixer's rows before its output matrix.
    mixed: Dev,
    /// The output of a sublayer.
    out: Dev,
    route_ids: Dev,
    route_weights: Dev,
    shared_hidden: Dev,
    shared: Dev,
    ngram_rows: Dev,
    ngram_embed: Dev,
    /// What the head reads.
    readout: Dev,
    logits: Dev,
    sampled: Dev,
    /// Rows `readout` and `logits` hold.
    step_rows: u32,
}

struct BoundQwen4 {
    config: Config,
    w: Widths,
    rows: Elem,
    window: WindowLimits,
    embed: SpkWeight,
    head: SpkWeight,
    inv_freq: Dev,
    last: MixW,
    blocks: Vec<BlockW>,
    ngram: Option<NgramW>,
    ring: Ring,
    bufs: Bufs,
    control: ControlAddrs,
}

/// The rows of a pass.
#[derive(Clone, Copy)]
enum Pass {
    /// Prompt rows, their ids in the engine's buffer.
    Prefill(PrefillRows),
    /// The window of a decode step, in the control block.
    Step { rows: u32 },
}

impl BoundQwen4 {
    fn at(&self, pass: Pass) -> SpkRowsAt {
        let ControlAddrs { ctl, slot, checkpoint_bitmap, checkpoint_out, .. } = self.control;
        match pass {
            Pass::Prefill(p) => {
                let PrefillRows { start: start_position, len: rows, ring_in, ring_out, .. } = p;
                SpkRowsAt { ctl: 0, slot, start_position, checkpoint_bitmap, checkpoint_out, rows, from_ctl: 0, ring_in, ring_out }
            }
            Pass::Step { rows } => SpkRowsAt { ctl, slot, rows, from_ctl: 1, ..Default::default() },
        }
    }

    /// `elements` further on in a row.
    fn along(&self, elements: u32) -> u64 {
        elements as u64 * self.rows.bytes()
    }

    fn linear(&self, sink: &mut dyn Backend, rows: u32, w: SpkWeight, x: Dev, y: Dev, epilogue: u32) -> Result<(), ArchError> {
        let a = SpkLinearV3Args { w, x, y, epilogue, rows, elem: self.rows as u32, ..Default::default() };
        Ok(sink.launch_v3(&V3Call::Linear(&a))?)
    }

    /// Gives the streams the output of the sublayer before, if there is one, and mixes the input of the
    /// next: `rows` rows from row `first` on, whose input goes to `x`.
    fn mix(&self, sink: &mut dyn Backend, [first, rows]: [u32; 2], m: &MixW, write: bool, x: Dev) -> Result<(), ArchError> {
        let (c, b, w, elem) = (&self.config, &self.bufs, &self.w, self.rows as u32);
        let from = |buffer: Dev, width: u32| buffer + first as u64 * self.along(width);
        let (streams, normed) = (from(b.streams, w.streams), from(b.normed, w.streams));
        let a = SpkStreamMixArgs {
            streams,
            update: from(b.out, w.d),
            gains: from(b.low, w.low) + self.along(c.rank as u32),
            weight: m.norm,
            out: normed,
            eps: c.eps,
            ops: if write { SPK_V3_MIX_WRITE | SPK_V3_MIX_NORM } else { SPK_V3_MIX_NORM },
            rows,
            branches: w.branches,
            d_model: w.d,
            gain_stride: w.low,
            elem,
            reserved: 0,
        };
        sink.launch_v3(&V3Call::StreamMix(&a))?;
        // The rows of a mix without gains are shorter; nobody reads the gains after them.
        let low = from(b.low, w.low);
        let (rank, branches) = (c.rank as u32, w.branches);
        let mix_in = SpkLinearV3Args { w: m.mix_in, x: normed, y: low, epilogue: SPK_V3_EPI_MIX_IN, rows, branches, rank, elem, ..Default::default() };
        sink.launch_v3(&V3Call::Linear(&mix_in))?;
        let mix_out =
            SpkLinearV3Args { w: m.mix_out, x: low, x_stride: m.mix_in.n, y: x, add: normed, epilogue: SPK_V3_EPI_MIX_OUT, rows, branches, rank, elem };
        Ok(sink.launch_v3(&V3Call::Linear(&mix_out))?)
    }

    /// The blocks over the rows of `pass`. The output of the last sublayer is still to be written.
    fn trunk(&self, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        sink.require_v3(&OPS)?;
        let (c, b, w, at, elem) = (&self.config, &self.bufs, &self.w, self.at(pass), self.rows as u32);
        let rows = at.rows;
        let ids = match pass {
            Pass::Prefill(_) => self.control.ids,
            Pass::Step { .. } => 0,
        };
        // Which rows of the table are read is known before anything else is, and they may come from
        // storage.
        if let Some(n) = &c.ngram {
            self.ngram_rows(sink, n, at, ids)?;
        }
        let a = SpkEmbedStreamsArgs { table: self.embed, ctl: at.ctl, ids, streams: b.streams, rows, branches: w.branches, elem, reserved: 0 };
        sink.launch_v3(&V3Call::EmbedStreams(&a))?;
        for (l, block) in self.blocks.iter().enumerate() {
            let mut write = l > 0;
            if let (Some(n), Some(nw)) = (c.ngram.as_ref().filter(|n| n.block == l), &self.ngram) {
                if write {
                    self.write(sink, rows)?;
                    write = false;
                }
                self.ngram_features(sink, n, nw, at)?;
            }
            self.mix(sink, [0, rows], &block.mixer_mix, write, b.x)?;
            self.mixer(sink, &block.mixer, at)?;
            self.mix(sink, [0, rows], &block.moe_mix, true, b.x)?;
            self.moe(sink, block, rows)?;
        }
        Ok(())
    }

    /// Gives the streams the output of the sublayer before.
    fn write(&self, sink: &mut dyn Backend, rows: u32) -> Result<(), ArchError> {
        let (b, w) = (&self.bufs, &self.w);
        let a = SpkStreamMixArgs {
            streams: b.streams,
            update: b.out,
            gains: b.low + self.along(self.config.rank as u32),
            ops: SPK_V3_MIX_WRITE,
            rows,
            branches: w.branches,
            d_model: w.d,
            gain_stride: w.low,
            elem: self.rows as u32,
            ..Default::default()
        };
        Ok(sink.launch_v3(&V3Call::StreamMix(&a))?)
    }

    fn ngram_rows(&self, sink: &mut dyn Backend, n: &NgramDims, at: SpkRowsAt, ids: Dev) -> Result<(), ArchError> {
        let mut a = SpkNgramRowsArgs {
            at,
            ids,
            out: self.bufs.ngram_rows,
            ring_offset: self.ring.context,
            max_n: n.max_n as u32,
            heads_per_n: n.heads_per_n as u32,
            eos: n.eos,
            ..Default::default()
        };
        a.multipliers[..n.multipliers.len()].copy_from_slice(&n.multipliers);
        a.head_rows[..n.head_rows.len()].copy_from_slice(&n.head_rows);
        a.head_offsets[..n.head_offsets.len()].copy_from_slice(&n.head_offsets);
        Ok(sink.launch_v3(&V3Call::NgramRows(&a))?)
    }

    fn ngram_features(&self, sink: &mut dyn Backend, n: &NgramDims, nw: &NgramW, at: SpkRowsAt) -> Result<(), ArchError> {
        let (b, w, elem) = (&self.bufs, &self.w, self.rows as u32);
        let (index, heads) = (b.ngram_rows, n.head_rows.len() as u32);
        let gather = SpkNgramGatherArgs { table: nw.table, index, out: b.ngram_embed, rows: at.rows, heads, elem, reserved: 0 };
        sink.launch_v3(&V3Call::NgramGather(&gather))?;
        self.linear(sink, at.rows, nw.proj, b.ngram_embed, b.wide, SPK_V3_EPI_NONE)?;
        let a = SpkNgramMixArgs {
            at,
            kv: b.wide,
            streams: b.streams,
            weight: nw.norms,
            conv: nw.conv,
            ring_offset: self.ring.ngram_window,
            eps: self.config.eps,
            branches: w.branches,
            d_model: w.d,
            taps: n.conv as u32,
            dilation: n.max_n as u32,
            elem,
        };
        Ok(sink.launch_v3(&V3Call::NgramMix(&a))?)
    }

    /// A mixer from `x` to `out`.
    fn mixer(&self, sink: &mut dyn Backend, mixer: &MixerW, at: SpkRowsAt) -> Result<(), ArchError> {
        let (c, b, w, rows, elem, eps) = (&self.config, &self.bufs, &self.w, at.rows, self.rows as u32, self.config.eps);
        let output = match *mixer {
            MixerW::DeltaNet { input, decay_beta, conv, decay, norm, output, state, window } => {
                let n = &c.delta_net;
                self.linear(sink, rows, input, b.x, b.wide, SPK_V3_EPI_NONE)?;
                let a = SpkGatedDeltaArgs {
                    at,
                    u: b.wide,
                    x: b.x,
                    out: b.mixed,
                    decay_beta,
                    conv,
                    decay_params: decay,
                    norm,
                    state_offset: state,
                    window_offset: window,
                    eps,
                    gate: match n.gate {
                        Gate::Sigmoid => SPK_V3_GATE_SIGMOID,
                        Gate::Silu => SPK_V3_GATE_SILU,
                    },
                    key_heads: n.key_heads as u32,
                    value_heads: w.value_heads,
                    key_dim: n.key_dim as u32,
                    value_dim: n.value_dim as u32,
                    taps: n.conv as u32,
                    d_model: w.d,
                    elem,
                    reserved: 0,
                };
                sink.launch_v3(&V3Call::GatedDelta(&a))?;
                output
            }
            MixerW::Sparse { input, norm, index, index_norm, output, layer, open } => {
                let (a, i, layers) = (&c.attention, &c.attention.index, c.sparse_blocks() as u32);
                let (q_heads, kv_heads, head_dim, stride) = (a.q_heads as u32, a.kv_heads as u32, w.head_dim, w.qkv);
                self.linear(sink, rows, input, b.x, b.wide, SPK_V3_EPI_NONE)?;
                self.linear(sink, rows, index, b.x, b.index, SPK_V3_EPI_NONE)?;
                let qkv = SpkQkvArgs {
                    at,
                    qkv: b.wide,
                    inv_freq: self.inv_freq,
                    q_weight: norm,
                    k_weight: norm + head_dim as u64 * 4,
                    eps,
                    q_scale: 1.0,
                    ops: SPK_V3_QKV_NORM | SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND,
                    stride,
                    layer,
                    layers,
                    q_heads,
                    kv_heads,
                    head_dim,
                    elem,
                };
                sink.launch_v3(&V3Call::Qkv(&qkv))?;
                let groups = SpkGroupIndexArgs {
                    at,
                    qk: b.index,
                    weight: index_norm,
                    // An index head turns by the first frequencies of the table.
                    inv_freq: self.inv_freq,
                    groups: b.groups,
                    ring_offset: open,
                    eps,
                    layer,
                    layers,
                    heads: i.heads as u32,
                    dim: i.dim as u32,
                    group: i.group as u32,
                    group_cap: w.group_cap,
                    elem,
                };
                sink.launch_v3(&V3Call::GroupIndex(&groups))?;
                let attend = SpkAttendV3Args {
                    at,
                    q: b.wide,
                    // The gate is the end of a row.
                    gate: b.wide + self.along(w.qkv - w.queries),
                    out: b.mixed,
                    tree: 0,
                    groups: b.groups,
                    stride,
                    window: 0,
                    group: i.group as u32,
                    group_cap: w.group_cap,
                    layer,
                    layers,
                    q_heads,
                    kv_heads,
                    head_dim,
                    elem,
                };
                sink.launch_v3(&V3Call::Attend(&attend))?;
                output
            }
        };
        self.linear(sink, rows, output, b.mixed, b.out, SPK_V3_EPI_NONE)
    }

    /// The MoE from `x` to `out`.
    fn moe(&self, sink: &mut dyn Backend, m: &BlockW, rows: u32) -> Result<(), ArchError> {
        let (b, top_k, elem) = (&self.bufs, self.config.moe.top_k as u32, self.rows as u32);
        let (ids, weights) = (b.route_ids, b.route_weights);
        let route = SpkRouteV3Args { gate: m.gate, x: b.x, ids, weights, rows, top_k, elem, reserved: 0 };
        sink.launch_v3(&V3Call::Route(&route))?;
        self.linear(sink, rows, m.shared_in, b.x, b.shared_hidden, SPK_V3_EPI_SWIGLU)?;
        self.linear(sink, rows, m.shared_out, b.shared_hidden, b.shared, SPK_V3_EPI_NONE)?;
        let experts = SpkExpertsV3Args { experts: m.experts, x: b.x, shared: b.shared, ids, weights, out: b.out, rows, top_k, elem, reserved: 0 };
        Ok(sink.launch_v3(&V3Call::Experts(&experts))?)
    }

    /// The last mix of the streams, of `rows` rows from row `first` on, for the head to read.
    fn read_out(&self, sink: &mut dyn Backend, first: u32, rows: u32) -> Result<(), ArchError> {
        self.mix(sink, [first, rows], &self.last, true, self.bufs.readout)
    }

    /// The logits of `rows` rows of the readout. `ctl` hears of a fault.
    fn logits(&self, sink: &mut dyn Backend, rows: u32, ctl: Dev) -> Result<(), ArchError> {
        let b = &self.bufs;
        let a = SpkHeadV3Args {
            head: self.head,
            x: b.readout,
            logits: b.logits,
            ctl,
            multiplier: 1.0,
            cap: 0.0,
            rows,
            vocab: self.w.vocab,
            elem: self.rows as u32,
            reserved: 0,
        };
        Ok(sink.launch_v3(&V3Call::Head(&a))?)
    }

    /// K14 over `rows` rows of logits.
    fn sample_verify(&self, sink: &mut dyn Backend, ops: u32, rows: u32) -> Result<(), ArchError> {
        let a = SpkSampleArgs {
            ctl: self.control.ctl,
            logits: self.bufs.logits,
            sampled: self.bufs.sampled,
            ops,
            rows,
            vocab: self.w.vocab,
            ring_entries: self.window.ring_entries as u32,
            ..Default::default()
        };
        Ok(sink.launch(&KernelCall::SampleVerify(&a))?)
    }

    fn no_drafter<T>(&self) -> Result<T, ArchError> {
        Err(ArchError::Unsupported(format!("{}: the draft layer is not part of the program", self.config.arch.name())))
    }
}

impl BoundArch for BoundQwen4 {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows.len == 0 {
            return Err(ArchError::Unsupported("empty prefill pass".into()));
        }
        if rows.mtp {
            return self.no_drafter();
        }
        self.trunk(Pass::Prefill(rows), sink)?;
        if rows.want_logits {
            self.read_out(sink, rows.len - 1, 1)?;
            self.logits(sink, 1, 0)?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if shape.drafter != Drafter::Off {
            return self.no_drafter();
        }
        if shape.head != HeadMode::Full {
            return Err(ArchError::Unsupported(format!("{}: the artifact has no Q2 screen", self.config.arch.name())));
        }
        let (rows, room) = (1 + shape.k as u32, self.bufs.step_rows.min(self.window.rows()));
        if rows > room {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, room - 1)));
        }
        if matches!(shape.part, StepPart::Whole | StepPart::TargetOnly) {
            self.trunk(Pass::Step { rows }, sink)?;
            self.read_out(sink, 0, rows)?;
        }
        if shape.part != StepPart::DraftOnly {
            self.logits(sink, rows, self.control.ctl)?;
        }
        match shape.part {
            StepPart::TargetOnly | StepPart::HeadOnly => Ok(()),
            StepPart::DraftOnly => self.sample_verify(sink, SPK_SV_VERIFY, rows),
            StepPart::Whole => self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, rows),
        }
    }

    fn emit_first(&self, _rows: PrefillRows, first: FirstToken, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if first.drafter != Drafter::Off {
            return self.no_drafter();
        }
        if first.sample {
            self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, 1)?;
        }
        Ok(())
    }

    fn outputs(&self) -> ProgramOutputs {
        ProgramOutputs { logits: self.bufs.logits, sampled: self.bufs.sampled }
    }
}

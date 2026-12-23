//! Qwen4 MoE's text model as a program over kernel families: the formulas of this module's reference
//! as launches of `sparkplug_core::backend_v3`, with K14 to sample. It runs a release's own weights:
//! Qwen's in the recipe `fp8`, NVIDIA's in `nvfp4`. They differ in the experts alone.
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
//!
//! the draft layer, with the token after each row:
//!   e = W_e · norm(embed[next]);  h_b = W_h · norm(h)_b + e      K01, K18, K03, K18, K03
//!   the block above with sparse attention, a last mix            as above
//!   draft = the best of a list of tokens by the head             K13 draft_head
//! ```
//!
//! **Rows.** Between launches, and in a slot, rows are FP32 or BF16 ([`Qwen4Arch::with_rows`]). In FP32
//! the reference backend computes what the reference model does, bit for bit; that is what the program
//! is checked by. BF16 is what a device would hold: half the state, and sums in FP32.
//!
//! **State.** The attention blocks' K and V are packed into one KV row per position, and their index
//! keys into one row per group, as the dense program packs its layers; the draft layer is one more. A
//! ring entry holds everything a token overwrites ([`Ring`]): 64.5 MB a token in the released model
//! with BF16 rows, nearly all of it the FP32 matrices of 30 DeltaNets.
//!
//! **Drafts.** The draft layer is part of a program that asks for it ([`Qwen4Arch::with_drafts`]), and
//! drafts up to [`MAX_DRAFTS`] tokens a step. It has a row for every token but the newest one: the
//! trunk's streams after the token, paired with the token that followed. A step gives it the rows of
//! its window with the tokens sampled from them, so a row the verification refuses is a row the next
//! step writes again. The second draft comes from the draft layer's own streams, one position on, and
//! leaves nothing either. A request that does not speculate leaves the layer without rows, as the
//! hybrid does: a later request that drafts resumes only as far as the layer has rows and computes the
//! rest again (`sparkplug_core::state`), and says the same.
//!
//! **Windows.** A window can also hold tokens the host drafted ([`Qwen4Arch::with_window`]). It costs a
//! ring entry a row.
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

/// The operations the program launches, and `draft_head` if it drafts. A backend that lacks one runs none.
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

/// The most tokens the draft layer drafts in a step. A chained pass begins from the ring entry of the
/// token it follows; a third draft would have to begin from one that no launch can name.
pub const MAX_DRAFTS: u8 = 2;

/// Qwen4 MoE as an architecture the engine runs.
#[derive(Debug, Clone)]
pub struct Qwen4Arch {
    id: ArchId,
    spec: ArchSpec,
    pub config: Config,
    rows: Elem,
    /// What the draft layer drafts in a step at most. 0: it is not part of the program.
    drafts: u8,
    /// The tokens it can draft: so many, listed in the artifact. None: all.
    shortlist: Option<u32>,
    /// Windows for the drafts of the host, and for those and the draft layer's.
    host: WindowLimits,
    window: WindowLimits,
}

impl Qwen4Arch {
    /// The architecture of an artifact that has every tensor it needs.
    pub fn from_store(store: &dyn WeightStore) -> Result<Qwen4Arch, ArchError> {
        let config = Artifact::open(store)?.config;
        if ![RecipeId::FP8, RecipeId::NVFP4].contains(&store.recipe()) {
            let why = "the program runs a release's own weights (recipes fp8 and nvfp4); convert the checkpoint again without --recipe";
            return Err(ArchError::Unsupported(format!("{} in {}: {why}", config.arch.name(), store.recipe().name())));
        }
        // The table the kernels rotate by is the one the parameters describe. One unit in the last place
        // is let through, as `RopeParams::check_table` does.
        if let Ok(t) = store.tensor(R::RopeInvFreq, None) {
            let (a, stored) = (&config.attention, f32_slice(t.host));
            let turning = Rotation::new(a.rope_theta, a.rotary_dim).of_heads(a.head_dim);
            let mut want = turning.frequencies().iter();
            let same = |s: &f32| want.next().is_some_and(|w| s.to_bits().abs_diff(w.to_bits()) <= 1);
            if !stored.iter().all(same) {
                return Err(ArchError::BadShape("ROPE_INV_FREQ is not the table of the artifact's own parameters; convert the checkpoint again".into()));
            }
        }
        let mut arch = Qwen4Arch::from_config(config)?;
        arch.shortlist = store.tensor(R::MtpShortlistIds, Some(arch.draft_layer())).ok().map(|t| t.desc.shape[0]);
        check_tensors(&arch, store)?;
        Ok(arch)
    }

    /// The architecture these parameters describe, with FP32 rows. Its draft layer waits to be asked for
    /// ([`Qwen4Arch::with_drafts`]): nobody has measured yet whether its drafts pay (ADR-014 §4.6).
    pub fn from_config(config: Config) -> Result<Qwen4Arch, ArchError> {
        // What the arguments of a launch and the rows of a slot can say.
        let (a, i, n) = (&config.attention, &config.attention.index, config.ngram.as_ref());
        let limits = [
            (a.head_dim % 2 != 0 || i.dim % 2 != 0 || i.dim > a.head_dim, "heads of odd widths, or an index wider than the attention"),
            ([0, config.draft as usize].iter().any(|d| (config.sparse_blocks() + d) * i.dim * 2 % i.group != 0), "index keys that are not whole bytes a token"),
            // A pass for a request that does not speculate leaves the draft layer's part of its checkpoints as
            // it was. On the grid no group is open, so nobody reads it.
            (config.draft && GRID as usize % i.group != 0, "a draft layer whose groups are open where checkpoints are taken"),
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
        let one = WindowLimits::with_ring(0, 2)?;
        Ok(Qwen4Arch { id: config.arch, spec, config, rows: Elem::F32, drafts: 0, shortlist: None, host: one, window: one })
    }

    /// The same program with rows of another format, between launches and in a slot.
    pub fn with_rows(self, rows: Elem) -> Qwen4Arch {
        Qwen4Arch { rows, ..self }
    }

    /// The same program with room for windows of host-drafted tokens (`engine::HostDrafter`).
    pub fn with_window(self, window: WindowLimits) -> Qwen4Arch {
        Qwen4Arch { host: window, ..self }.fitted()
    }

    /// The same program with at most `drafts` tokens a step from the model's draft layer. With 0, as it
    /// opens, the layer has no part in it: neither launches nor state.
    pub fn with_drafts(self, drafts: u8) -> Result<Qwen4Arch, ArchError> {
        let most = if self.config.draft { MAX_DRAFTS } else { 0 };
        if drafts > most {
            return Err(ArchError::Unsupported(format!("{}: {drafts} drafts a step (at most {most})", self.config.arch.name())));
        }
        Ok(Qwen4Arch { drafts, ..self }.fitted())
    }

    /// The windows both kinds of drafts need, and the ring for them.
    ///
    /// Row `r` of a window leaves its state in the entry `r + 1` after the window's first one. A chained
    /// pass leaves the draft layer's one entry after the last row's at most, and may not come round to
    /// the first either: a step whose tokens the host samples again begins there.
    fn fitted(mut self) -> Qwen4Arch {
        let chained = self.drafts > 1;
        self.window = WindowLimits { max_k: self.host.max_k.max(self.drafts), ring_entries: self.host.ring_entries.max(self.drafts + 2 + chained as u8) };
        (self.spec.max_k, self.spec.max_window_k) = (self.drafts, self.window.max_k);
        self
    }

    /// The layer of the draft layer's tensors: the one after the blocks.
    fn draft_layer(&self) -> u16 {
        self.config.mixers.len() as u16
    }

    /// Attention blocks whose rows a slot holds.
    fn kv_blocks(&self) -> usize {
        self.config.sparse_blocks() + (self.drafts > 0) as usize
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
        // The tensor's shape says first how many experts there are. A launch wants one of them: `n` hidden
        // elements by `k` of the model, in a record that is its share of the bytes.
        let experts = |layer| -> Result<SpkWeight, ArchError> {
            let all = w(R::MoeExperts, layer)?;
            Ok(SpkWeight { n: c.moe.hidden as u32, k: c.dim as u32, stride_bytes: all.bytes / c.moe.experts as u64, ..all })
        };
        let mix = |[norm, mix_in, mix_out]: [R; 3], layer| -> Result<MixW, ArchError> {
            Ok(MixW { norm: at(norm, layer)?, mix_in: w(mix_in, layer)?, mix_out: w(mix_out, layer)? })
        };
        let ring = Ring::of(c, e, self.drafts > 0);
        let block = |b: usize, state: BlockState| -> Result<BlockW, ArchError> {
            let l = Some(b as u16);
            Ok(BlockW {
                mixer_mix: mix([R::ResidMixerNorm, R::ResidMixerMixIn, R::ResidMixerMixOut], l)?,
                mixer: match state {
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
                    BlockState::Sparse { layer, open } => MixerW::Sparse(SparseW {
                        input: w(R::AttnQkv, l)?,
                        norm: at(R::AttnQkNorm, l)?,
                        index: w(R::AttnIdxQk, l)?,
                        index_norm: at(R::AttnIdxNorm, l)?,
                        output: w(R::AttnOproj, l)?,
                        layer,
                        open,
                    }),
                },
                moe_mix: mix([R::ResidFfnNorm, R::ResidFfnMixIn, R::ResidFfnMixOut], l)?,
                moe: MoeW { gate: w(R::MoeGate, l)?, shared_in: w(R::MoeSharedW1, l)?, shared_out: w(R::MoeSharedW2, l)?, experts: experts(l)? },
            })
        };
        let mut blocks = ring.blocks.iter().enumerate().map(|(b, state)| block(b, *state)).collect::<Result<Vec<_>, _>>()?;
        let draft = if self.drafts > 0 {
            let (b, l) = (blocks.pop().expect("the ring has a part for the draft layer"), Some(self.draft_layer()));
            let MixerW::Sparse(attention) = b.mixer else { unreachable!("the draft layer's block has sparse attention") };
            // One matrix over the other, and one row of factors after the other.
            let (proj, norms, d) = (w(R::DraftProj, l)?, at(R::DraftNorms, l)?, c.dim as u32);
            let half = SpkWeight { bytes: proj.bytes / 2, n: d, ..proj };
            Some(DraftW {
                embed_norm: norms,
                embed_proj: half,
                hidden_norm: norms + d as u64 * 4,
                hidden_proj: SpkWeight { dev: proj.dev + half.bytes, ..half },
                mixer_mix: b.mixer_mix,
                attention,
                moe_mix: b.moe_mix,
                moe: b.moe,
                last: mix([R::FinalNorm, R::FinalMixIn, R::FinalMixOut], l)?,
                shortlist: self.shortlist.map(|n| Ok::<_, ArchError>((at(R::MtpShortlistIds, l)?, n))).transpose()?,
                most: self.drafts,
            })
        } else {
            None
        };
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
            kv_blocks: self.kv_blocks() as u32,
            ring,
            bufs: Bufs {
                streams: s("streams")?,
                draft_streams: if draft.is_some() { s("draft_streams")? } else { 0 },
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
            draft,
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
    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq> {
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
            let (experts, hidden) = (c.moe.experts as u32, c.moe.hidden as u32);
            match (recipe, l == Some(self.draft_layer())) {
                // Its release left the draft layer's in BF16.
                (RecipeId::NVFP4, true) => all.one(R::MoeExperts, l, RawBf16, &[experts, 3 * hidden, d]),
                (RecipeId::NVFP4, false) => all.one(R::MoeExperts, l, Nvfp4, &[experts, hidden, d]),
                _ => all.one(R::MoeExperts, l, Fp8B128, &[experts, hidden, d]),
            }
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
            if let Some(n) = self.shortlist {
                all.one(R::MtpShortlistIds, l, RawU32, &[n]);
            }
        }
        all.list
    }

    fn state_geometry(&self) -> StateGeometry {
        let (c, a, bytes) = (&self.config, &self.config.attention, self.rows.bytes() as usize);
        let layers = self.kv_blocks();
        StateGeometry {
            kv_layers: 1,
            kv_row_bytes: (layers * 2 * a.kv_heads * a.head_dim * bytes) as u32,
            index_key_bytes: (layers * a.index.dim * bytes / a.index.group) as u32,
            recurrent_bytes: Ring::of(c, self.rows, self.drafts > 0).bytes,
            checkpoint_grid: GRID,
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
        let draft = (self.drafts > 0).then(|| ("draft_streams", row(w.streams)));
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
        ScratchPlan { buffers: buffers.into_iter().chain(draft).map(|(name, bytes)| (name.to_string(), bytes.max(16))).collect() }
    }

    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        Ok(Box::new(self.bind_program(weights, scratch, recipe)?))
    }

    /// Its attention is of the families K15 and K16.
    fn needs_dense_kernels(&self) -> bool {
        true
    }

    fn needs_v3(&self) -> Vec<V3Op> {
        OPS.into_iter().chain((self.drafts > 0).then_some(V3Op::DraftHead)).collect()
    }
}

/// Tokens from one checkpoint of the recurrent state to the next.
const GRID: u32 = 64;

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
    /// The blocks', and the draft layer's after them if it takes part.
    blocks: Vec<BlockState>,
    ngram_window: u64,
    context: u64,
    /// Whole lines of a device, 128 bytes: entries and checkpoints lie one after another, and every
    /// part of one begins at a line, too.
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
    fn of(c: &Config, rows: Elem, draft: bool) -> Ring {
        let (n, i, w, e) = (&c.delta_net, &c.attention.index, Widths::of(c), rows.bytes());
        let matrices = w.values as u64 * n.key_dim as u64 * 4;
        let (window, open) = (w.channels as u64 * (n.conv as u64 - 1) * e, (i.group as u64 - 1) * i.dim as u64 * e);
        let deltas = c.mixers.iter().filter(|m| **m == MixerKind::DeltaNet).count() as u64;
        let (mut delta, mut layer, mut at) = (0, 0, deltas * matrices);
        let blocks = c.mixers.iter().chain(draft.then_some(&MixerKind::SparseAttention)).map(|m| match m {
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
        Ring { blocks, ngram_window: at, context, bytes: (context + 4 * before as u64).next_multiple_of(128) }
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
    Sparse(SparseW),
}

/// A sparse attention, and where its state lies.
struct SparseW {
    input: SpkWeight,
    norm: Dev,
    index: SpkWeight,
    index_norm: Dev,
    output: SpkWeight,
    layer: u32,
    open: u64,
}

struct MoeW {
    gate: SpkWeight,
    shared_in: SpkWeight,
    shared_out: SpkWeight,
    experts: SpkWeight,
}

struct BlockW {
    mixer_mix: MixW,
    mixer: MixerW,
    moe_mix: MixW,
    moe: MoeW,
}

struct DraftW {
    embed_norm: Dev,
    embed_proj: SpkWeight,
    hidden_norm: Dev,
    hidden_proj: SpkWeight,
    mixer_mix: MixW,
    attention: SparseW,
    moe_mix: MixW,
    moe: MoeW,
    last: MixW,
    /// The tokens it can draft, and how many; none: every token.
    shortlist: Option<(Dev, u32)>,
    /// Drafts a step.
    most: u8,
}

struct NgramW {
    proj: SpkWeight,
    norms: Dev,
    conv: Dev,
    table: SpkWeight,
}

struct Bufs {
    /// The trunk's. After its last block they stay as they are to the end of the step: the draft layer
    /// reads them, and a second time when the host samples the step's tokens again.
    streams: Dev,
    draft_streams: Dev,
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
    draft: Option<DraftW>,
    ngram: Option<NgramW>,
    /// Attention blocks in a KV row.
    kv_blocks: u32,
    ring: Ring,
    bufs: Bufs,
    control: ControlAddrs,
}

/// Rows of streams, `[rows, branches, d]`: `rows` of them, from row `first` of a buffer on. What a mix
/// keeps of a row has the same place in its own buffer.
#[derive(Clone, Copy)]
struct Streams {
    at: Dev,
    first: u32,
    rows: u32,
}

/// What the streams get before a mix reads them.
#[derive(Clone, Copy)]
enum Update {
    Nothing,
    /// The output of the sublayer before, times the gains of its mix.
    Sublayer,
    /// The rows at `x`, as they are.
    Plain,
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

    /// The trunk's streams.
    fn trunk_rows(&self, first: u32, rows: u32) -> Streams {
        Streams { at: self.bufs.streams, first, rows }
    }

    /// The draft layer's.
    fn draft_rows(&self, first: u32, rows: u32) -> Streams {
        Streams { at: self.bufs.draft_streams, first, rows }
    }

    /// Row `first` of a buffer whose rows have `width` elements.
    fn row(&self, buffer: Dev, first: u32, width: u32) -> Dev {
        buffer + first as u64 * self.along(width)
    }

    /// Gives the streams `update`, and with the factors of a `norm` leaves them normalised in `normed`.
    fn update(&self, sink: &mut dyn Backend, s: Streams, update: Update, norm: Option<Dev>) -> Result<(), ArchError> {
        let (c, b, w) = (&self.config, &self.bufs, &self.w);
        let (write, update, gains) = match update {
            Update::Nothing => (0, 0, 0),
            Update::Sublayer => (SPK_V3_MIX_WRITE, self.row(b.out, s.first, w.d), self.row(b.low, s.first, w.low) + self.along(c.rank as u32)),
            Update::Plain => (SPK_V3_MIX_WRITE, self.row(b.x, s.first, w.d), 0),
        };
        let a = SpkStreamMixArgs {
            streams: self.row(s.at, s.first, w.streams),
            update,
            gains,
            weight: norm.unwrap_or(0),
            out: if norm.is_some() { self.row(b.normed, s.first, w.streams) } else { 0 },
            eps: c.eps,
            ops: if norm.is_some() { write | SPK_V3_MIX_NORM } else { write },
            rows: s.rows,
            branches: w.branches,
            d_model: w.d,
            gain_stride: w.low,
            elem: self.rows as u32,
            reserved: 0,
        };
        Ok(sink.launch_v3(&V3Call::StreamMix(&a))?)
    }

    /// Gives the streams `update`, and mixes the input of the next sublayer out of them. The input of the
    /// first of the rows goes to `x`.
    fn mix(&self, sink: &mut dyn Backend, s: Streams, m: &MixW, update: Update, x: Dev) -> Result<(), ArchError> {
        let (c, b, w, rows, elem) = (&self.config, &self.bufs, &self.w, s.rows, self.rows as u32);
        self.update(sink, s, update, Some(m.norm))?;
        // The rows of a mix without gains are shorter; nobody reads the gains after them.
        let (normed, low) = (self.row(b.normed, s.first, w.streams), self.row(b.low, s.first, w.low));
        let (rank, branches) = (c.rank as u32, w.branches);
        let mix_in = SpkLinearV3Args { w: m.mix_in, x: normed, y: low, epilogue: SPK_V3_EPI_MIX_IN, rows, branches, rank, elem, ..Default::default() };
        sink.launch_v3(&V3Call::Linear(&mix_in))?;
        let mix_out =
            SpkLinearV3Args { w: m.mix_out, x: low, x_stride: m.mix_in.n, y: x, add: normed, epilogue: SPK_V3_EPI_MIX_OUT, rows, branches, rank, elem };
        Ok(sink.launch_v3(&V3Call::Linear(&mix_out))?)
    }

    /// The blocks over the rows of `pass`. The output of the last sublayer is still to be written.
    fn trunk(&self, pass: Pass, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let ops = OPS.into_iter().chain(self.draft.as_ref().map(|_| V3Op::DraftHead));
        sink.require_v3(&ops.collect::<Vec<_>>())?;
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
        let all = self.trunk_rows(0, rows);
        for (l, block) in self.blocks.iter().enumerate() {
            let mut update = if l > 0 { Update::Sublayer } else { Update::Nothing };
            if let (Some(n), Some(nw)) = (c.ngram.as_ref().filter(|n| n.block == l), &self.ngram) {
                if l > 0 {
                    self.update(sink, all, update, None)?;
                    update = Update::Nothing;
                }
                self.ngram_features(sink, n, nw, at)?;
            }
            self.mix(sink, all, &block.mixer_mix, update, b.x)?;
            self.mixer(sink, &block.mixer, at)?;
            self.mix(sink, all, &block.moe_mix, Update::Sublayer, b.x)?;
            self.moe(sink, &block.moe, rows)?;
        }
        Ok(())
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
        match *mixer {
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
                self.linear(sink, rows, output, b.mixed, b.out, SPK_V3_EPI_NONE)
            }
            MixerW::Sparse(ref s) => {
                self.append(sink, s, at)?;
                self.attend(sink, s, at, 0)
            }
        }
    }

    /// The first half of a sparse attention, from `x`: q, k, v and the gate in `wide`, K, V and index keys
    /// in the slot, and the groups each row picks.
    fn append(&self, sink: &mut dyn Backend, s: &SparseW, at: SpkRowsAt) -> Result<(), ArchError> {
        let (c, b, w, rows, elem, eps) = (&self.config, &self.bufs, &self.w, at.rows, self.rows as u32, self.config.eps);
        let (a, i, layers, layer) = (&c.attention, &c.attention.index, self.kv_blocks, s.layer);
        self.linear(sink, rows, s.input, b.x, b.wide, SPK_V3_EPI_NONE)?;
        self.linear(sink, rows, s.index, b.x, b.index, SPK_V3_EPI_NONE)?;
        let qkv = SpkQkvArgs {
            at,
            qkv: b.wide,
            inv_freq: self.inv_freq,
            q_weight: s.norm,
            k_weight: s.norm + w.head_dim as u64 * 4,
            eps,
            q_scale: 1.0,
            ops: SPK_V3_QKV_NORM | SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND,
            stride: w.qkv,
            layer,
            layers,
            q_heads: a.q_heads as u32,
            kv_heads: a.kv_heads as u32,
            head_dim: w.head_dim,
            elem,
        };
        sink.launch_v3(&V3Call::Qkv(&qkv))?;
        let groups = SpkGroupIndexArgs {
            at,
            qk: b.index,
            weight: s.index_norm,
            // An index head turns by the first frequencies of the table.
            inv_freq: self.inv_freq,
            groups: b.groups,
            ring_offset: s.open,
            eps,
            layer,
            layers,
            heads: i.heads as u32,
            dim: i.dim as u32,
            group: i.group as u32,
            group_cap: w.group_cap,
            elem,
        };
        Ok(sink.launch_v3(&V3Call::GroupIndex(&groups))?)
    }

    /// The second half, to `out`: the rows `at`, which are those from row `first` on of what
    /// [`Self::append`] left. Each keeps its place.
    fn attend(&self, sink: &mut dyn Backend, s: &SparseW, at: SpkRowsAt, first: u32) -> Result<(), ArchError> {
        let (a, b, w) = (&self.config.attention, &self.bufs, &self.w);
        let (q, mixed) = (self.row(b.wide, first, w.qkv), self.row(b.mixed, first, w.queries));
        let attend = SpkAttendV3Args {
            at,
            q,
            // The gate is the end of a row.
            gate: q + self.along(w.qkv - w.queries),
            out: mixed,
            tree: 0,
            groups: b.groups + first as u64 * w.group_cap as u64 * 4,
            stride: w.qkv,
            window: 0,
            group: a.index.group as u32,
            group_cap: w.group_cap,
            layer: s.layer,
            layers: self.kv_blocks,
            q_heads: a.q_heads as u32,
            kv_heads: a.kv_heads as u32,
            head_dim: w.head_dim,
            elem: self.rows as u32,
        };
        sink.launch_v3(&V3Call::Attend(&attend))?;
        self.linear(sink, at.rows, s.output, mixed, self.row(b.out, first, w.d), SPK_V3_EPI_NONE)
    }

    /// The MoE from `x` to `out`.
    fn moe(&self, sink: &mut dyn Backend, m: &MoeW, rows: u32) -> Result<(), ArchError> {
        let (b, top_k, elem) = (&self.bufs, self.config.moe.top_k as u32, self.rows as u32);
        let (ids, weights) = (b.route_ids, b.route_weights);
        let route = SpkRouteV3Args { gate: m.gate, x: b.x, ids, weights, rows, top_k, elem, reserved: 0 };
        sink.launch_v3(&V3Call::Route(&route))?;
        self.linear(sink, rows, m.shared_in, b.x, b.shared_hidden, SPK_V3_EPI_SWIGLU)?;
        self.linear(sink, rows, m.shared_out, b.shared_hidden, b.shared, SPK_V3_EPI_NONE)?;
        let experts = SpkExpertsV3Args { experts: m.experts, x: b.x, shared: b.shared, ids, weights, out: b.out, rows, top_k, elem, reserved: 0 };
        Ok(sink.launch_v3(&V3Call::Experts(&experts))?)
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

    /// K14 over `rows` rows of logits, whose tokens are at `sampled`.
    fn sample_verify(&self, sink: &mut dyn Backend, ops: u32, rows: u32, sampled: Dev) -> Result<(), ArchError> {
        let a = SpkSampleArgs {
            ctl: self.control.ctl,
            logits: self.bufs.logits,
            sampled,
            ops,
            rows,
            vocab: self.w.vocab,
            ring_entries: self.window.ring_entries as u32,
            ..Default::default()
        };
        Ok(sink.launch(&KernelCall::SampleVerify(&a))?)
    }

    /// The draft layer if `d` asks for it, and the drafts it is to make.
    fn drafter(&self, d: Drafter) -> Result<Option<(&DraftW, u8)>, ArchError> {
        let refused = |why: String| Err(ArchError::Unsupported(format!("{}: {why}", self.config.arch.name())));
        match &self.draft {
            _ if d == Drafter::Off => Ok(None),
            None => refused("the draft layer is not part of this program".into()),
            Some(w) if d.drafts() > w.most => refused(format!("{} drafts a step (at most {})", d.drafts(), w.most)),
            Some(w) => Ok(Some((w, d.drafts()))),
        }
    }

    /// The rows `ids` of a table, one after another.
    fn gather(&self, sink: &mut dyn Backend, table: SpkWeight, ids: Dev, rows: u32, out: Dev) -> Result<(), ArchError> {
        let a = SpkEmbedStreamsArgs { table, ctl: 0, ids, streams: out, rows, branches: 1, elem: self.rows as u32, reserved: 0 };
        Ok(sink.launch_v3(&V3Call::EmbedStreams(&a))?)
    }

    /// `rows` rows of `width` elements over their RMS, times the factors at `weight`.
    fn norm(&self, sink: &mut dyn Backend, [rows, width]: [u32; 2], x: Dev, weight: Dev, out: Dev) -> Result<(), ArchError> {
        let (eps, elem) = (self.config.eps, self.rows as u32);
        let a = SpkStreamMixArgs { streams: x, weight, out, eps, ops: SPK_V3_MIX_NORM, rows, branches: 1, d_model: width, elem, ..Default::default() };
        Ok(sink.launch_v3(&V3Call::StreamMix(&a))?)
    }

    /// Gives the draft layer the rows `at`: `streams`, each after a token, paired with the token that
    /// followed, at `next`. Its K, V and index keys go into the slot, its streams to `draft_streams`, and
    /// what [`Self::attend`] reads stays where [`Self::append`] left it.
    fn pair(&self, sink: &mut dyn Backend, d: &DraftW, at: SpkRowsAt, streams: Dev, next: Dev) -> Result<(), ArchError> {
        let (b, w, rows) = (&self.bufs, &self.w, at.rows);
        self.gather(sink, self.embed, next, rows, b.x)?;
        self.norm(sink, [rows, w.d], b.x, d.embed_norm, b.out)?;
        self.linear(sink, rows, d.embed_proj, b.out, b.x, SPK_V3_EPI_NONE)?;
        // One norm over all streams, one product for each.
        self.norm(sink, [rows, w.streams], streams, d.hidden_norm, b.normed)?;
        self.linear(sink, rows * w.branches, d.hidden_proj, b.normed, b.draft_streams, SPK_V3_EPI_NONE)?;
        self.mix(sink, self.draft_rows(0, rows), &d.mixer_mix, Update::Plain, b.x)?;
        self.append(sink, &d.attention, at)
    }

    /// Draft `j`, into `ctl->window_ids[1 + j]`: the rest of the draft layer after the attention of the
    /// rows `s`, for the one of them that `ctl->commit_row` names. Its streams end up in row 0.
    fn draft(&self, sink: &mut dyn Backend, d: &DraftW, s: Streams, j: u8) -> Result<(), ArchError> {
        let (b, w, ctl) = (&self.bufs, &self.w, self.control.ctl);
        let mut update = Update::Sublayer;
        if (s.first, s.rows) != (0, 1) {
            self.update(sink, s, update, None)?;
            update = Update::Nothing;
            let bytes = s.rows as u64 * self.along(w.streams);
            let rows = SpkWeight { dev: self.row(s.at, s.first, w.streams), bytes, format: self.rows as u32, n: s.rows, k: w.streams, ..Default::default() };
            self.gather(sink, rows, ctl + SpkStepCtl::COMMIT_ROW_OFFSET, 1, s.at)?;
        }
        let one = Streams { first: 0, rows: 1, ..s };
        self.mix(sink, one, &d.moe_mix, update, b.x)?;
        self.moe(sink, &d.moe, 1)?;
        self.mix(sink, one, &d.last, Update::Sublayer, b.x)?;
        let (ids, count) = d.shortlist.unwrap_or_default();
        let out = ctl + SpkStepCtl::window_id_offset(1 + j as usize);
        let a = SpkDraftHeadArgs { head: self.head, ids, x: b.x, out, rows: 1, count, elem: self.rows as u32, reserved: 0 };
        Ok(sink.launch_v3(&V3Call::DraftHead(&a))?)
    }

    /// The drafts after the first, up to `n`. The control block has moved on: `position` is the place of
    /// the newest token, which has no row yet. Pass `j` pairs the draft layer's own streams with draft
    /// `j − 1`. The next step writes its rows again, with the trunk's streams and the token that came.
    fn chain(&self, sink: &mut dyn Backend, d: &DraftW, n: u8) -> Result<(), ArchError> {
        for j in 1..n {
            let at = SpkRowsAt { start_position: j as u64 - 1, ..self.at(Pass::Step { rows: 1 }) };
            self.pair(sink, d, at, self.bufs.draft_streams, self.control.ctl + SpkStepCtl::window_id_offset(j as usize))?;
            self.attend(sink, &d.attention, at, 0)?;
            self.draft(sink, d, self.draft_rows(0, 1), j)?;
        }
        Ok(())
    }

    /// Everything of a step after its sampling: the draft layer's rows for the window, the verification,
    /// and the drafts for the next step.
    fn after_sampling(&self, sink: &mut dyn Backend, rows: u32, drafter: Drafter) -> Result<(), ArchError> {
        let b = &self.bufs;
        let Some((d, drafts)) = self.drafter(drafter)? else {
            return self.sample_verify(sink, SPK_SV_VERIFY, rows, b.sampled);
        };
        // Before the verification moves the control block: row `r` is at `position + r`, and which row
        // it will keep is not known, so all of them attend.
        let at = self.at(Pass::Step { rows });
        self.pair(sink, d, at, b.streams, b.sampled)?;
        if drafts > 0 {
            self.attend(sink, &d.attention, at, 0)?;
        }
        self.sample_verify(sink, SPK_SV_VERIFY, rows, b.sampled)?;
        if drafts > 0 {
            self.draft(sink, d, self.draft_rows(0, rows), 0)?;
            self.chain(sink, d, drafts)?;
        }
        Ok(())
    }
}

impl BoundArch for BoundQwen4 {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if rows.len == 0 {
            return Err(ArchError::Unsupported("empty prefill pass".into()));
        }
        let pass = Pass::Prefill(rows);
        let draft = self.drafter(if rows.mtp { Drafter::Track } else { Drafter::Off })?;
        self.trunk(pass, sink)?;
        if let Some((d, _)) = draft {
            // The draft layer reads the streams of every row after the last block, with the token after it.
            self.update(sink, self.trunk_rows(0, rows.len), Update::Sublayer, None)?;
            self.pair(sink, d, self.at(pass), self.bufs.streams, self.control.ids + 4)?;
        }
        Ok(())
    }

    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        self.drafter(shape.drafter)?;
        if shape.head != HeadMode::Full {
            return Err(ArchError::Unsupported(format!("{}: the artifact has no Q2 screen", self.config.arch.name())));
        }
        if shape.entries > 1 {
            return Err(ArchError::Unsupported(format!("{}: a step program of {} slots", self.config.arch.name(), shape.entries)));
        }
        let (rows, room) = (1 + shape.k as u32, self.bufs.step_rows.min(self.window.rows()));
        if rows > room {
            return Err(ArchError::Unsupported(format!("K = {} (at most {})", shape.k, room - 1)));
        }
        if shape.drafter.drafts() > 1 && rows + 2 > self.window.ring_entries as u32 {
            // The chained pass would write over the state this step began from.
            return Err(ArchError::Unsupported(format!("chained drafts after a window of {rows} rows in a ring of {} entries", self.window.ring_entries)));
        }
        if matches!(shape.part, StepPart::Whole | StepPart::TargetOnly) {
            self.trunk(Pass::Step { rows }, sink)?;
            self.mix(sink, self.trunk_rows(0, rows), &self.last, Update::Sublayer, self.bufs.readout)?;
        }
        if shape.part != StepPart::DraftOnly {
            self.logits(sink, rows, self.control.ctl)?;
        }
        match shape.part {
            StepPart::TargetOnly | StepPart::HeadOnly => Ok(()),
            StepPart::DraftOnly => self.after_sampling(sink, rows, shape.drafter),
            StepPart::Whole if shape.drafter == Drafter::Off => self.sample_verify(sink, SPK_SV_SAMPLE | SPK_SV_VERIFY, rows, self.bufs.sampled),
            StepPart::Whole => {
                self.sample_verify(sink, SPK_SV_SAMPLE, rows, self.bufs.sampled)?;
                self.after_sampling(sink, rows, shape.drafter)
            }
        }
    }

    fn outputs(&self) -> ProgramOutputs {
        ProgramOutputs { logits: self.bufs.logits, sampled: self.bufs.sampled }
    }
}

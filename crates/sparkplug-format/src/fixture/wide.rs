//! Artifacts as wide as the released models, for what depends on a width.
//!
//! A device kernel looks at the shapes it is given before it chooses how to run. Its production paths
//! ask for 512 columns or more, or for a number of scales that fills whole lines; the tiny fixtures are
//! 64 to 192 wide, so tests on them run other code than the models do. Here every tile and every expert
//! record is the released model's, and so are the parameters that a kernel gets as arguments. What is
//! cut is how many there are:
//!
//! - of blocks: one of each kind that matters ([`nemochonk`], [`qwen4`], [`muse`]);
//! - of experts: [`EXPERTS`] for the 512 and the 256, more than a token is routed to;
//! - of tokens, in the vocabulary and the shortlist: the tiny fixtures', with their tokenizers;
//! - of rows in the n-gram table.
//!
//! One of these numbers decides something on a device: the rows of the head. So few run on the model's
//! kernels, but all in one round, with each tile split into ranges of columns, and the model's head takes
//! several rounds of whole tiles. A test of that sets `vocab_size` to more than 36,864 in the parameters
//! of NemoChonk-Nano or Muse-Glimmer (Qwen4's n-gram hash goes by its vocabulary). NemoChonk-Nano's
//! tokenizer then has too few tokens for it, which `verify` minds and opening does not.
//!
//! No checkpoint stands behind such an artifact. The weights are random and are drawn in the formats
//! they are stored in ([`artifact`]), scaled so that activations stay of an ordinary size from the
//! embeddings to the logits. It has the architecture id of the model, so whatever goes by the id (the
//! routing, the choice of a backend) does what it does for the model; its provenance says what it is.
use rayon::prelude::*;
use serde_json::{json, Value};
use sparkplug_core::layouts::{packed_int4::RUN, ExpertGeom, FP8_BLOCK};
use sparkplug_core::numerics::{f32_bytes, f32_to_bf16, f32_to_bf16_bytes, f32_to_e4m3, f32_to_f16_bytes};
use sparkplug_core::weights::{TensorFormat, TensorRole as R};
use sparkplug_core::{ArchId, RecipeId};

use super::{muse as tiny_muse, qwen4 as tiny_qwen4, tekken_json, Rng, N_SPECIAL, SHORTLIST, VOCAB};
use crate::convert::dflash::Drafter;
use crate::convert::inventory::{tensors, Dims, Planned, SecKey};
use crate::convert::muse::MuseBlock;
use crate::convert::qwen4::{Config, DeltaNet, Mixer, Moe, Ngram, NgramHash, SparseAttention};
use crate::convert::write::{section_flags, select_rows};
use crate::formats::int4::{self, Int4Matrix};
use crate::formats::mxfp8::{self, Mxfp8Matrix};
use crate::formats::{fp8, nvfp4, packed_int4, q2, raw};
use crate::header::{FLAG_HAS_MTP, FLAG_HAS_Q2_SCREEN, FLAG_HAS_TOKTAB, FLAG_REPRODUCIBLE};
use crate::image::{desc, ImageBuilder};
use crate::tables::SectionKind;
use crate::toktab::TokTab;
use crate::FormatError;

/// Experts of a routed layer.
pub const EXPERTS: u64 = 16;
/// The blocks of [`nemochonk`] that most tests want: a GDP and a DSA mixer, each before a latent MoE.
pub const BLOCKS: &str = "ME*E";
/// An excerpt of the released model's own pattern with every kind of block it has: a GDP mixer before a
/// dense MLP, alone and before a latent MoE, and a DSA mixer.
pub const EVERY_BLOCK: &str = "M-M*EME";
/// Rows from which the heads of [`qwen4`]'s n-gram table count up to a prime: 10,000,000 in the model.
const NGRAM_ROWS_FROM: u64 = 1000;

/// NemoChonk-Nano's parameters with the blocks of `pattern` (WEIGHT_FORMAT.md §4.2), for the recipes
/// `w25-int4-mxfp8` and `mxfp4`. It has the MTP block and its draft head.
pub fn nemochonk(pattern: &str) -> Value {
    json!({
        "dim": 3072, "n_layers": pattern.len(), "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": VOCAB, "max_position_embeddings": 1 << 20, "hybrid_layer_pattern": pattern,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
        "moe": {"num_experts": EXPERTS, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        "mtp": {"n_layers": 1},
    })
}

/// The hybrid at the edge of K04's FP8 path (CUDA_KERNELS.md K04, "The FP8 path"): each of the matrices that
/// `--prefill-fp8` names has 1,024 rows, the fewest that the path takes, and everything else is about as small as in the
/// tiny fixture, of which the path takes no matrix. All nine classes are there, and a mixer comes behind them, so that
/// each of them has a part in the state of a slot. It has the id of the model, so its router prunes.
pub fn fp8_edge() -> Value {
    json!({
        "dim": 1024, "n_layers": 5, "head_dim": 32, "hidden_dim": 1024, "n_heads": 30, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": VOCAB, "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-*EM",
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        "moe": {"num_experts": EXPERTS, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 1024, "expert_latent_dim": 64},
        "gdp": {"n_qk_heads": 8, "n_v_heads": 8, "qk_head_dim": 16, "v_head_dim": 16, "conv_kernel_size": 4, "num_householder": 3},
        "mtp": {"n_layers": 1},
    })
}

/// Qwen4-35B-A3B's parameters for two blocks, one with each mixer, for the recipes `fp8`, `nvfp4` and
/// `int4-fp8`. The first has the n-gram layer, and the draft layer is there.
pub fn qwen4() -> Value {
    let (vocab, eos) = (VOCAB as u64, tiny_qwen4::EOS as u64);
    let hash = NgramHash::derive(vocab, 3, 16, NGRAM_ROWS_FROM, 1234);
    let c = Config {
        arch: ArchId::QWEN4_MOE,
        vocab,
        dim: 2048,
        norm_eps: 1e-6,
        max_position: 1 << 20,
        bos: Some(eos),
        eos: vec![tiny_qwen4::TURN_END as u64, eos],
        mixers: vec![Mixer::DeltaNet, Mixer::SparseAttention],
        branches: 4,
        rank: 256,
        delta_net: DeltaNet { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128, conv: 4, gate: "sigmoid".into() },
        attention: SparseAttention {
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 1e7,
            index_heads: 4,
            index_dim: 128,
            index_group: 4,
            index_budget: 2048,
        },
        moe: Moe { experts: EXPERTS, top_k: 8, hidden: 512, shared_hidden: 512 },
        ngram: Some(Ngram { block: 0, embed_dim: 2048, heads_per_n: 8, max_n: 3, conv: 4, table_rows: hash.rows().next_multiple_of(512), hash, eos, parts: 1 }),
        draft: true,
    };
    c.to_canonical()
}

/// Muse-Glimmer-1.5-30B's parameters for two layers, for the recipes `packed-int4`, which is the release,
/// and `int4`: one attends to a window and turns its queries and keys, the other attends to everything and
/// has no positions.
pub fn muse() -> Value {
    let block = MuseBlock {
        post_norm_eps: 1e-8,
        q_scale: 3.87,
        windows: vec![Some(2048), None],
        rotary: vec![true, false],
        logit_multiplier: 0.196_116_135_138_184_04,
        logit_softcap: 20.0,
    };
    json!({
        "sparkplug_arch": ArchId::DENSE_GQA.name(), "dim": 6656, "n_layers": 2, "head_dim": 128, "hidden_dim": 19968, "n_heads": 32, "n_kv_heads": 2,
        "norm_eps": 1e-5, "vocab_size": VOCAB, "rope_theta": 500_000.0, "rope_scaling": null, "max_position_embeddings": 1 << 20,
        "tied_embeddings": false, "rope_layout": "rotate_half",
        "bos_token_id": tiny_muse::BOS, "eos_token_ids": tiny_muse::EOS, "block": block.to_canonical(),
    })
}

/// [`muse`] with its DFlash-2 drafter, for the recipe `packed-int4`: one layer of the released drafter's
/// five, which reads the output of the first of the model's two.
pub fn muse_with_drafter() -> Value {
    let drafter = Drafter {
        layers: 1,
        q_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        hidden: 19968,
        norm_eps: 1e-5,
        windows: vec![Some(2048)],
        taps: vec![0],
        mask_token: VOCAB as u64 - 1,
        block: 16,
        conv_taps: 2,
        conv_groups: 416,
        selector_rank: 256,
        selector_top_k: 16,
    };
    let mut params = muse();
    params["drafter"] = drafter.to_canonical();
    params
}

/// The file of an artifact with every tensor that `params` and `recipe` call for, full of random
/// numbers: the same for the same `seed`. `params` are those of a function of this module, with
/// whatever a test changes in them. Most tests of a sparse attention want a smaller budget for its
/// index: it leaves nothing out of a context of up to 2,048 tokens.
pub fn artifact(params: &Value, recipe: RecipeId, seed: u64) -> Result<Vec<u8>, FormatError> {
    let params = serde_json::to_vec_pretty(params).expect("serialisable");
    let dims = Dims::from_params(&params)?;
    let shortlist = dims.is_hybrid().then_some(SHORTLIST as u64);
    let mut planned = tensors(&dims, recipe, shortlist, None)?;
    planned.sort_by_key(|t| t.section);

    let numbers = Numbers::new(&dims, recipe, seed);
    let bytes: Vec<Vec<u8>> = planned.par_iter().enumerate().map(|(i, t)| numbers.tensor(t, &mut Rng::new(seed << 32 | i as u64))).collect();

    let mut flags = FLAG_HAS_TOKTAB | FLAG_REPRODUCIBLE;
    if planned.iter().any(|t| t.section == SecKey::Mtp) {
        flags |= FLAG_HAS_MTP;
    }
    if planned.iter().any(|t| t.role == R::HeadQ2Codes) {
        flags |= FLAG_HAS_Q2_SCREEN;
    }
    let mut b = ImageBuilder::new(dims.arch, recipe).flags(flags);
    let tokenizer = match (&dims.dense, &dims.qwen4) {
        (Some(d), _) if d.block.is_some() => tiny_muse::TOKENIZER_JSON.to_string(),
        (_, Some(_)) => tiny_qwen4::TOKENIZER_JSON.to_string(),
        _ => tekken_json(),
    };
    let provenance = json!({
        "converter": {"name": "sparkplug", "version": env!("CARGO_PKG_VERSION")},
        "arch": dims.arch.name(), "recipe": recipe.name(), "weights_license": "test fixture (synthetic)",
        "sources": shortlist.map_or(json!({}), |rows| json!({"shortlist": {"rows": rows}})),
        "notes": ["a test fixture: random weights in the widths of a released model"],
    });
    b.meta(SectionKind::MetaParams, params)?;
    b.meta(SectionKind::MetaTokTab, TokTab::from_json(tokenizer.as_bytes())?.encode())?;
    b.meta(SectionKind::MetaTokenizerJson, tokenizer.into_bytes())?;
    b.meta(SectionKind::MetaProvenance, provenance.to_string().into_bytes())?;
    let mut last = None;
    for (t, bytes) in planned.iter().zip(bytes) {
        let (kind, index) = t.section.kind_and_index();
        let section = match last {
            Some((key, section)) if key == t.section => section,
            _ => b.section(kind, index, section_flags(t.section))?,
        };
        last = Some((t.section, section));
        let mut d = desc(&t.name, t.role as u16, t.layer, t.format as u16, &t.shape, t.bytes);
        (d.group, d.tile_rows, d.stride_bytes, d.sub_offsets) = (t.group, t.tile_rows, t.stride, t.sub_offsets);
        d.aux = if t.format == TensorFormat::RawE4M3 { TABLE_SCALE.to_bits() as u64 } else { t.aux };
        b.tensor(section, d, bytes)?;
    }
    b.build()
}

/// The one scale of an n-gram table: its values are about 1.
const TABLE_SCALE: f32 = 1.0 / E4M3_RMS;

/// Root mean squares of the codes below, before their scales.
const INT4_RMS: f32 = 4.64;
const E4M3_RMS: f32 = 6.76;
const E2M1_RMS: f32 = 2.93;
const W25_RMS: f32 = 1.12;

/// What the tensors are made of.
struct Numbers<'a> {
    dims: &'a Dims,
    recipe: RecipeId,
    /// The head in INT4, with the two parts that are made of it: its screen and the draft head's rows.
    head: Int4Matrix,
    screen: (Vec<u8>, Vec<u8>),
    shortlist: Vec<u32>,
}

impl Numbers<'_> {
    fn new(dims: &Dims, recipe: RecipeId, seed: u64) -> Numbers<'_> {
        let head = int4_matrix(&mut Rng::new(!seed), dims.vocab as usize, dims.d as usize, gain(dims, R::HeadInt4));
        // Regular tokens, about every other one.
        let shortlist = (0..SHORTLIST).map(|i| (N_SPECIAL + i * (VOCAB - N_SPECIAL) / SHORTLIST) as u32).collect();
        Numbers { dims, recipe, screen: q2::build(&head), head, shortlist }
    }

    fn tensor(&self, t: &Planned, rng: &mut Rng) -> Vec<u8> {
        use TensorFormat::*;
        let (n, k, gain) = (t.shape[0] as usize, t.shape[t.shape.len() - 1] as usize, gain(self.dims, t.role));
        match (t.role, t.format) {
            (R::HeadInt4, Int4G32T16) => int4::pack(&self.head),
            (R::MtpDraftHead, _) => int4::pack(&select_rows(&self.head, &self.shortlist)),
            (R::HeadQ2Codes, _) => self.screen.0.clone(),
            (R::HeadQ2Params, _) => self.screen.1.clone(),
            (R::MtpShortlistIds, _) => raw::u32_bytes(&self.shortlist),
            (R::RopeInvFreq, _) => raw::f32_bytes(&self.dims.rope_table().expect("a model that turns").1),
            (R::MoeExperts, format) => (0..n).flat_map(|_| expert(rng, self.dims.expert_geom(), format, gain)).collect(),
            (_, Int4G32T16) => int4::pack(&int4_matrix(rng, n, k, gain)),
            (_, Mxfp8T16) => mxfp8::pack(&mxfp8_matrix(rng, n, k, gain)),
            (_, PackedInt4G256) if t.tile_rows == 1 => packed_int4::pack_rows(&packed_rows(rng, n, k, gain), 1e-5),
            (_, PackedInt4G256) => packed_int4::pack_tiles(&packed_rows(rng, n, k, gain)),
            (_, RawE4M3) => e4m3(rng, n * k),
            (_, RawBf16) => f32_to_bf16_bytes(&self.values(t, rng)),
            (_, RawF32) => f32_bytes(&self.values(t, rng)),
            (role, format) => unreachable!("{role:?} in {}", format.name()),
        }
    }

    /// The values of a tensor of floats.
    fn values(&self, t: &Planned, rng: &mut Rng) -> Vec<f32> {
        let (all, width) = (t.shape.iter().map(|&n| n as usize).product::<usize>(), t.shape[t.shape.len() - 1] as usize);
        let mut w = Vec::with_capacity(all);
        let mut normal = |n: usize, mean: f32, std: f32| w.extend((0..n).map(|_| mean + std * rng.normal()));
        match t.role {
            // The hybrid has the logits of three streams after two of its norms.
            R::FinalNorm | R::MoeShortcut if self.dims.is_hybrid() => {
                normal(all - 3, 1.0, 0.1);
                normal(3, 0.0, 1.0);
            }
            R::DsaIdxQnorm | R::DsaIdxKnorm | R::MtpIdxNorms => {
                normal(width, 1.0, 0.1);
                normal(width, 0.0, 0.05);
            }
            // States that forget over a few tokens to a few hundred.
            R::GdpDecayParams => {
                normal(width, 0.0, 1.0);
                normal(width, -3.0, 1.0);
            }
            // As Muse-Glimmer's release has them: the program adds one.
            R::ResidMixerNorm | R::ResidFfnNorm if self.recipe == RecipeId::PACKED_INT4 => normal(all, 0.0, 0.1),
            R::ResidMixerNorm | R::ResidFfnNorm | R::FinalNorm | R::GdpOnorm | R::MoeLatentNorm | R::MtpNorms => normal(all, 1.0, 0.1),
            R::AttnQkNorm | R::AttnIdxNorm | R::NgramNorms | R::DraftNorms | R::DflashNorms | R::DflashLayerNorms => normal(all, 1.0, 0.1),
            // As in `super::muse_packed`.
            R::DflashQkNorm => normal(all, 1.3, 0.2),
            R::DflashConvBase => normal(all, 0.5, 0.3),
            R::DflashSelBefore => normal(all, 0.0, 1.0),
            R::DflashSelAfter => normal(all, 0.0, 3.0),
            R::ResidMixerLogits | R::ResidFfnLogits | R::EmbedTok => normal(all, 0.0, 1.0),
            R::GdpConv | R::NgramConv => normal(all, 0.0, 0.5),
            R::MoeRouterBias => normal(all, 0.0, 0.1),
            role => normal(all, 0.0, gain(self.dims, role) / (width as f32).sqrt()),
        }
        w
    }
}

/// How large the outputs of a projection are next to its inputs. Qwen4's are its tiny fixture's, with
/// which gates open and close; the softcap bends Muse-Glimmer's logits.
fn gain(dims: &Dims, role: R) -> f32 {
    match role {
        R::HeadInt4 if dims.dense.is_some() => 24.0,
        R::DflashConvProj => 0.3,
        _ if dims.qwen4.is_none() => 1.0,
        R::HeadInt4 => 6.0,
        R::ResidMixerMixIn | R::ResidFfnMixIn | R::FinalMixIn | R::MoeGate => 4.0,
        R::ResidMixerMixOut | R::ResidFfnMixOut | R::FinalMixOut | R::MoeSharedW1 => 3.0,
        R::MoeSharedW2 | R::DraftProj => 1.0,
        _ => 2.0,
    }
}

/// A scale for codes with the root mean square `rms` in a row of `k`, a quarter up or down from the one
/// that gives outputs `gain` times as large as the inputs.
fn scale(rng: &mut Rng, k: usize, gain: f32, rms: f32) -> f32 {
    gain / ((k as f32).sqrt() * rms) * (0.75 + 0.5 * rng.uniform())
}

/// The E8M0 of the nearest power of two.
fn e8m0(scale: f32) -> u8 {
    (127.0 + scale.log2().round()) as u8
}

fn bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut b = vec![0; n.next_multiple_of(8)];
    b.chunks_exact_mut(8).for_each(|c| c.copy_from_slice(&rng.next_u64().to_le_bytes()));
    b.truncate(n);
    b
}

/// E4M3 codes of ±1 to ±15: every sign and mantissa, the exponents 0 to 3.
fn e4m3(rng: &mut Rng, n: usize) -> Vec<u8> {
    bytes(rng, n).into_iter().map(|b| (b & 0x80) | (7 + (b >> 3 & 3)) << 3 | (b & 7)).collect()
}

/// Every code as often, around a zero point of 7 or 8.
fn int4_matrix(rng: &mut Rng, n: usize, k: usize, gain: f32) -> Int4Matrix {
    let groups = n * (k / 32);
    Int4Matrix {
        n,
        k,
        codes: bytes(rng, n * k).into_iter().map(|b| b & 15).collect(),
        zp: bytes(rng, groups).into_iter().map(|b| 7 + (b & 1)).collect(),
        scale: (0..groups).map(|_| f32_to_bf16(scale(rng, k, gain, INT4_RMS))).collect(),
        clipped: vec![false; groups],
    }
}

/// The same as a release has them: in runs of 256, around offsets that are no whole numbers.
fn packed_rows(rng: &mut Rng, n: usize, k: usize, gain: f32) -> packed_int4::Rows {
    let runs = n * k / RUN;
    let scales: Vec<f32> = (0..runs).map(|_| scale(rng, k, gain, INT4_RMS)).collect();
    let offsets: Vec<f32> = (0..runs).map(|_| -7.0 - rng.uniform()).collect();
    packed_int4::Rows { k, codes: bytes(rng, n * k / 2), scales: f32_to_f16_bytes(&scales), offsets: f32_to_f16_bytes(&offsets) }
}

fn mxfp8_matrix(rng: &mut Rng, n: usize, k: usize, gain: f32) -> Mxfp8Matrix {
    let e8m0 = (0..n * (k / 32)).map(|_| e8m0(scale(rng, k, gain, E4M3_RMS))).collect();
    Mxfp8Matrix { n, k, codes: e4m3(rng, n * k), e8m0, lossless: true, max_abs_err: 0.0 }
}

/// The record of one expert: `W1` with rows of `k_lat`, then `W2` with rows of `n_mid`. All codes of W25,
/// MXFP4 and NVFP4 are numbers.
fn expert(rng: &mut Rng, g: ExpertGeom, format: TensorFormat, gain: f32) -> Vec<u8> {
    let weights = g.n_mid * g.k_lat;
    let scales = |rng: &mut Rng, n: usize, width: usize, rms: f32| (0..n).map(|_| scale(rng, width, gain, rms)).collect::<Vec<f32>>();
    let mut record = vec![];
    match format {
        TensorFormat::W25Q2 => {
            for width in [g.k_lat, g.n_mid] {
                record.extend(bytes(rng, weights / 4));
                record.extend(f32_to_f16_bytes(&scales(rng, weights / 64, width, W25_RMS)));
            }
        }
        TensorFormat::Mxfp4 => {
            for width in [g.k_lat, g.n_mid] {
                record.extend(bytes(rng, weights / 2));
                record.extend(scales(rng, weights / 32, width, E2M1_RMS).into_iter().map(e8m0));
            }
        }
        TensorFormat::Fp8B128 => {
            let blocks = g.n_mid.div_ceil(FP8_BLOCK) * g.k_lat.div_ceil(FP8_BLOCK);
            let part = |name: &str| {
                let width = if name.starts_with("down_proj") { g.n_mid } else { g.k_lat };
                Ok(if name.ends_with("scale_inv") { f32_bytes(&scales(rng, blocks, width, E4M3_RMS)) } else { e4m3(rng, weights) })
            };
            record = fp8::assemble(g, part).expect("parts of the sizes it asks for");
        }
        TensorFormat::Nvfp4 => {
            let part = |name: &str| {
                let width = if name.starts_with("down_proj") { g.n_mid } else { g.k_lat };
                // ModelOpt's second scale brings those of the groups near the top of their range.
                let scale_2 = gain / ((width as f32).sqrt() * E2M1_RMS) / 256.0;
                Ok(match name.rsplit_once('.').map(|(_, tensor)| tensor) {
                    Some("weight") => bytes(rng, weights / 2),
                    Some("weight_scale") => {
                        scales(rng, weights / ExpertGeom::NVFP4_GROUP, width, E2M1_RMS).into_iter().map(|s| f32_to_e4m3(s / scale_2)).collect()
                    }
                    Some("weight_scale_2") => f32_bytes(&[scale_2]),
                    // Of the activations, for whoever quantizes them: another number than any that is applied.
                    _ => f32_bytes(&[0.01]),
                })
            };
            record = nvfp4::assemble(g, part).expect("parts of the sizes it asks for");
        }
        TensorFormat::RawBf16 => {
            for (n, width) in [(2 * weights, g.k_lat), (weights, g.n_mid)] {
                let std = gain / (width as f32).sqrt();
                record.extend(f32_to_bf16_bytes(&(0..n).map(|_| std * rng.normal()).collect::<Vec<_>>()));
            }
        }
        other => unreachable!("experts in {}", other.name()),
    }
    record
}

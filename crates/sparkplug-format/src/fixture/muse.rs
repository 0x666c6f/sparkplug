//! The tiny Muse-Glimmer fixture: a seeded, scaled-down checkpoint with the names, the shapes, the
//! `config.json` and the kind of `tokenizer.json` of the released model — text model, vision tower and
//! projector — which converts to a `tiny_dense` artifact with Muse-Glimmer's block
//! ([`crate::convert::muse`]).
//!
//! Five layers, so that the pattern counted back from the last one (global, local × 3, global) is
//! not the one counted from the first; a window of 8 positions, so that a prompt of a few dozen
//! tokens is longer than it; sublayers whose output is so small that the ε of the norm after them
//! matters. The INT4 weights sit on their grid, as the dense fixture's do; the norms around zero and
//! the embeddings do not convert exactly, and the released ones do not either.
//!
//! [`oracle_logits`] is a forward pass in f64 over the checkpoint, written from the reference
//! implementation and compared with it: `tests/data/muse_glimmer_ref.py` runs transformers' own
//! model on this checkpoint, and `tests/muse.rs` holds the oracle to its logits.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::numerics::round_bf16;
use sparkplug_core::RecipeId;

use super::dense::{bf16_bytes, frequency, grid_matrix, matvec, rms_norm, rope};
use super::{Rng, D, HIDDEN, VOCAB};
use crate::convert::safetensors::{self, Checkpoint};
use crate::convert::{convert, ConvertOptions, ConvertReport};
use crate::FormatError;

pub const LAYERS: usize = 5;
pub const Q_HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const WINDOW: u64 = 8;
pub const MAX_POSITION: u64 = 4096;

/// The checkpoint's tokenizer: 512 ids, with the settings and the names of the released file's
/// (`tests/data/tokenizer_json/generate.py`).
pub const TOKENIZER_JSON: &str = include_str!("../../tests/data/tokenizer_json/muse_mini.json");
/// `<|begin_of_text|>`.
pub const BOS: u32 = 496;
/// `<|end_of_text|>` and `<|eot|>`, which end a text and a turn.
pub const EOS: [u32; 2] = [497, 499];

/// Which checkpoint [`write_checkpoint`] writes. The weights are the seed's alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Variant {
    /// The sliding window of the local layers.
    pub window: u64,
    /// `config.json` leaves the per-layer lists to the defaults of the reference class.
    pub implied_layers: bool,
}

impl Default for Variant {
    fn default() -> Self {
        Variant { window: WINDOW, implied_layers: false }
    }
}

impl Variant {
    pub fn tag(&self) -> String {
        format!("w{}{}", self.window, if self.implied_layers { "-implied" } else { "" })
    }
}

/// Whether layer `l` attends to everything, without positions.
pub fn is_global(l: usize) -> bool {
    l == 0 || l == 4
}

pub fn config_json(v: Variant) -> String {
    let mut text = json!({
        "model_type": "muse_glimmer_text", "hidden_size": D, "intermediate_size": HIDDEN, "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "vocab_size": VOCAB,
        "hidden_activation": "silu", "attention_bias": false, "attention_dropout": 0.0, "tie_word_embeddings": false,
        "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.5, "final_logit_softcapping": 20.0,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "max_position_embeddings": MAX_POSITION,
        "sliding_window": v.window, "initializer_range": 0.02, "use_cache": true,
        "bos_token_id": BOS, "eos_token_id": EOS[0], "pad_token_id": 500,
    });
    if !v.implied_layers {
        text["layer_types"] = (0..LAYERS).map(|l| if is_global(l) { "full_attention" } else { "sliding_attention" }).collect();
        text["layer_rope_theta"] = (0..LAYERS).map(|l| if is_global(l) { json!(0) } else { json!(500000.0) }).collect();
    }
    let c = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer", "sparkplug_arch": "tiny_dense", "dtype": "bfloat16",
        "image_token_id": 505, "video_token_id": 504, "out_hidden_size": 4 * VISION_D, "projector_hidden_size": 16, "projector_hidden_act": "gelu",
        "text_config": text,
        "vision_config": {
            "model_type": "muse_glimmer_vision", "hidden_size": VISION_D, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1,
            "patch_size": 2, "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 2, "pos_emb_width": 2, "max_position_embeddings": 4,
            "hidden_act": "gelu", "layer_norm_eps": 1e-5, "layer_types": ["full_attention"], "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    });
    serde_json::to_string_pretty(&c).unwrap()
}

/// Width of the tiny vision tower.
const VISION_D: usize = 8;

/// Name, type, shape and bytes of the tensors of a checkpoint.
pub(super) type Tensors = Vec<(String, &'static str, Vec<u64>, Vec<u8>)>;

pub(super) fn put(list: &mut Tensors, name: impl Into<String>, shape: &[usize], w: &[f32]) {
    assert_eq!(shape.iter().product::<usize>(), w.len());
    list.push((name.into(), "BF16", shape.iter().map(|&x| x as u64).collect(), bf16_bytes(w)));
}

pub(super) fn normal(rng: &mut Rng, n: usize, mean: f32, std: f32) -> Vec<f32> {
    (0..n).map(|_| mean + std * rng.normal()).collect()
}

fn text_tensors(rng: &mut Rng) -> Tensors {
    let mut list = Tensors::new();
    let (q, kv) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    // Mean squares near 1e-6 after a sublayer: far above the ε of its norm (1e-8), below the other
    // norms' (1e-5).
    const SMALL: f32 = 1.0 / 1024.0;
    for l in 0..LAYERS {
        let n = |s: &str| format!("model.language_model.layers.{l}.{s}.weight");
        put(&mut list, n("input_layernorm"), &[D], &normal(rng, D, 0.0, 0.1));
        put(&mut list, n("self_attn.q_proj"), &[q, D], &grid_matrix(rng, q, D, 1.0));
        put(&mut list, n("self_attn.k_proj"), &[kv, D], &grid_matrix(rng, kv, D, 1.0));
        put(&mut list, n("self_attn.v_proj"), &[kv, D], &grid_matrix(rng, kv, D, 1.0));
        put(&mut list, n("self_attn.gate_proj"), &[q, D], &grid_matrix(rng, q, D, 2.0));
        put(&mut list, n("self_attn.o_proj"), &[D, q], &grid_matrix(rng, D, q, SMALL));
        put(&mut list, n("post_attention_layernorm"), &[D], &normal(rng, D, -0.3, 0.1));
        put(&mut list, n("pre_feedforward_layernorm"), &[D], &normal(rng, D, 0.0, 0.1));
        put(&mut list, n("mlp.gate_proj"), &[HIDDEN, D], &grid_matrix(rng, HIDDEN, D, 1.0));
        put(&mut list, n("mlp.up_proj"), &[HIDDEN, D], &grid_matrix(rng, HIDDEN, D, 1.0));
        put(&mut list, n("mlp.down_proj"), &[D, HIDDEN], &grid_matrix(rng, D, HIDDEN, SMALL));
        put(&mut list, n("post_feedforward_layernorm"), &[D], &normal(rng, D, -0.3, 0.1));
    }
    put(&mut list, "model.language_model.norm.weight", &[D], &normal(rng, D, 1.0, 0.1));
    // Rows whose lengths differ by up to 2⁷: only their directions reach the model.
    let mut embed = Vec::with_capacity(VOCAB * D);
    for _ in 0..VOCAB {
        let scale = 2f32.powi((rng.next_u64() % 8) as i32 - 5);
        embed.extend(normal(rng, D, 0.0, scale));
    }
    put(&mut list, "model.language_model.embed_tokens.weight", &[VOCAB, D], &embed);
    // Logits of standard deviation about 12 after the multiplier: the softcap of 20 bends them.
    put(&mut list, "lm_head.weight", &[VOCAB, D], &grid_matrix(rng, VOCAB, D, 24.0));
    list
}

/// The vision tower of [`config_json`], every tensor the released checkpoint has. It projects to the `d_text`
/// columns of the text model.
pub(super) fn vision_tensors(rng: &mut Rng, d_text: usize) -> Tensors {
    let mut list = Tensors::new();
    let (d, mlp, out, proj) = (VISION_D, 16, 4 * VISION_D, 16);
    let mut random = |name: &str, shape: &[usize]| {
        let n = shape.iter().product();
        put(&mut list, name, shape, &normal(rng, n, 0.0, 0.1));
    };
    random("model.vision_tower.patch_embedder.patch_embedding.weight", &[d, 3 * 2 * 2 * 2]);
    random("model.vision_tower.patch_embedder.position_embedding_table.weight", &[4, d]);
    for n in ["ln_pre", "ln_post", "layers.0.norm1", "layers.0.norm2"] {
        random(&format!("model.vision_tower.{n}.weight"), &[d]);
        random(&format!("model.vision_tower.{n}.bias"), &[d]);
    }
    for n in ["q_proj", "k_proj", "v_proj", "proj"] {
        random(&format!("model.vision_tower.layers.0.attn.{n}.weight"), &[d, d]);
        random(&format!("model.vision_tower.layers.0.attn.{n}.bias"), &[d]);
    }
    for (n, i, o) in [("fc1", d, mlp), ("fc2", mlp, d)] {
        random(&format!("model.vision_tower.layers.0.mlp.{n}.weight"), &[o, i]);
        random(&format!("model.vision_tower.layers.0.mlp.{n}.bias"), &[o]);
    }
    random("model.vision_adapter.fc1.weight", &[proj, out]);
    random("model.vision_adapter.fc2.weight", &[proj, proj]);
    random("model.vision_projection.weight", &[d_text, proj]);
    list
}

/// Tensors of the vision tower and its projector in the fixture's checkpoint.
pub const VISION_TENSORS: u64 = 25;

/// Writes the checkpoint of `seed` under `dir` (`tiny-muse-<tag>/`), in two shards with their
/// index, and returns its directory.
pub fn write_checkpoint(dir: &Path, seed: u64, variant: Variant) -> Result<PathBuf, FormatError> {
    let mut rng = Rng::new(seed ^ 0x6715_3E00);
    let mut list = text_tensors(&mut rng);
    list.extend(vision_tensors(&mut rng, D));
    write_files(dir.join(format!("tiny-muse-{}", variant.tag())), &list, &config_json(variant))
}

/// Writes a checkpoint of `list` with the files that every one of the model's has.
pub(super) fn write_files(ck: PathBuf, list: &Tensors, config: &str) -> Result<PathBuf, FormatError> {
    std::fs::create_dir_all(&ck).map_err(|e| FormatError::io(ck.display(), e))?;
    let w = |name: &str, b: &[u8]| {
        let p = ck.join(name);
        std::fs::write(&p, b).map_err(|e| FormatError::io(p.display(), e))
    };
    let mut map = serde_json::Map::new();
    let half = list.len() / 2;
    for (i, part) in [&list[..half], &list[half..]].into_iter().enumerate() {
        let shard = format!("model-0000{}-of-00002.safetensors", i + 1);
        map.extend(part.iter().map(|t| (t.0.clone(), json!(shard))));
        w(&shard, &safetensors::encode(part))?;
    }
    let total: usize = list.iter().map(|t| t.3.len()).sum();
    w("model.safetensors.index.json", json!({"metadata": {"total_size": total}, "weight_map": map}).to_string().as_bytes())?;
    w("config.json", config.as_bytes())?;
    w("generation_config.json", json!({"bos_token_id": BOS, "eos_token_id": EOS, "do_sample": true, "top_p": 0.95}).to_string().as_bytes())?;
    w("tokenizer.json", TOKENIZER_JSON.as_bytes())?;
    Ok(ck)
}

/// Generates the checkpoint of `seed` in `variant` under `dir` and converts it (recipe `int4`,
/// reproducible, verified). Returns the checkpoint directory and the report.
pub fn build_artifact(dir: &Path, seed: u64, variant: Variant) -> Result<(PathBuf, ConvertReport), FormatError> {
    let ck = write_checkpoint(dir, seed, variant)?;
    let mut o = ConvertOptions::new(&ck, dir.join(format!("tiny-muse-{}.splug", variant.tag())));
    o.recipe = RecipeId::INT4;
    o.reproducible = true;
    o.force = true;
    o.threads = Some(2);
    let report = convert(&o)?;
    Ok((ck, report))
}

/// A part of the model the oracle can do without, to see that a test would miss it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    /// The norm of an embedding.
    EmbedNorm,
    /// The norm of each q and k head.
    QkNorm,
    /// The factor on the normalised queries.
    QueryScale,
    /// Global layers without positions: rotated like the others.
    Nope,
    /// The window of the local layers: they attend to everything.
    Window,
    /// The sigmoid gate on the attention's output.
    Gate,
    /// The norms after the sublayers.
    PostNorms,
    /// The smaller ε of those norms: the other norms' instead.
    PostNormEps,
    /// The factor on the logits.
    Multiplier,
    /// The softcap of the logits.
    Softcap,
}

impl Feature {
    pub const ALL: [Feature; 10] = [
        Feature::EmbedNorm,
        Feature::QkNorm,
        Feature::QueryScale,
        Feature::Nope,
        Feature::Window,
        Feature::Gate,
        Feature::PostNorms,
        Feature::PostNormEps,
        Feature::Multiplier,
        Feature::Softcap,
    ];
}

/// The logits after each of `tokens` (position `i` is `tokens[i]`), by a textbook forward pass in
/// f64 over the source checkpoint at `checkpoint`, whose parameters it reads for itself.
pub fn oracle_logits(checkpoint: &Path, tokens: &[u32]) -> Result<Vec<Vec<f64>>, FormatError> {
    Oracle::default().logits(checkpoint, tokens)
}

/// [`oracle_logits`], departing from the model in one way or both.
#[derive(Debug, Clone, Copy, Default)]
pub struct Oracle {
    /// The part the model lacks.
    pub missing: Option<Feature>,
    /// Vectors a program keeps between its kernels are rounded to BF16, as `sparkplug-models` keeps
    /// them. What is left between the program and this oracle is the program's f32 arithmetic, so a
    /// test can ask for a hundred times the agreement it can ask of the exact model.
    pub bf16: bool,
}

impl Oracle {
    pub fn logits(&self, checkpoint: &Path, tokens: &[u32]) -> Result<Vec<Vec<f64>>, FormatError> {
        forward(self, checkpoint, tokens)
    }
}

fn forward(o: &Oracle, checkpoint: &Path, tokens: &[u32]) -> Result<Vec<Vec<f64>>, FormatError> {
    let has = |f: Feature| o.missing != Some(f);
    let kept = |x: Vec<f64>| -> Vec<f64> {
        if o.bf16 {
            x.into_iter().map(|x| round_bf16(x as f32) as f64).collect()
        } else {
            x
        }
    };
    let ck = Checkpoint::open(checkpoint)?;
    let c: Value = serde_json::from_slice(&ck.file("config.json")?).map_err(|e| FormatError::Inventory(e.to_string()))?;
    let c = &c["text_config"];
    let int = |k: &str| c[k].as_u64().unwrap_or_else(|| panic!("config.json: {k}")) as usize;
    let num = |k: &str| c[k].as_f64().unwrap_or_else(|| panic!("config.json: {k}"));
    let (d, layers, hq, hkv, hd) = (int("hidden_size"), int("num_hidden_layers"), int("num_attention_heads"), int("num_key_value_heads"), int("head_dim"));
    let (eps, post_eps) = (num("rms_norm_eps"), if has(Feature::PostNormEps) { num("post_norm_eps") } else { num("rms_norm_eps") });
    let theta = c["rope_parameters"]["rope_theta"].as_f64().unwrap();
    let freqs: Vec<f64> = (0..hd / 2).map(|i| frequency(hd, theta, i)).collect();
    // A layer list, or every fourth layer from the last one back.
    let implied = |l: usize| (layers - 1 - l) % 4 == 0;
    let full = |l: usize| c["layer_types"].get(l).map_or(implied(l), |t| t == "full_attention");
    let nope = |l: usize| c["layer_rope_theta"].get(l).map_or(implied(l), |t| t.as_f64() == Some(0.0));

    let t = |name: &str| -> Result<Vec<f64>, FormatError> { Ok(ck.read_f32(name)?.into_iter().map(f64::from).collect()) };
    let centred = |name: &str| -> Result<Vec<f64>, FormatError> { Ok(kept(t(name)?.into_iter().map(|w| 1.0 + w).collect())) };
    struct Layer {
        norms: [Vec<f64>; 4],
        q: Vec<f64>,
        k: Vec<f64>,
        v: Vec<f64>,
        attn_gate: Vec<f64>,
        o: Vec<f64>,
        gate: Vec<f64>,
        up: Vec<f64>,
        down: Vec<f64>,
    }
    let mut blocks = Vec::new();
    for l in 0..layers {
        let n = |s: &str| format!("model.language_model.layers.{l}.{s}.weight");
        blocks.push(Layer {
            norms: [
                centred(&n("input_layernorm"))?,
                centred(&n("post_attention_layernorm"))?,
                centred(&n("pre_feedforward_layernorm"))?,
                centred(&n("post_feedforward_layernorm"))?,
            ],
            q: t(&n("self_attn.q_proj"))?,
            k: t(&n("self_attn.k_proj"))?,
            v: t(&n("self_attn.v_proj"))?,
            attn_gate: t(&n("self_attn.gate_proj"))?,
            o: t(&n("self_attn.o_proj"))?,
            gate: t(&n("mlp.gate_proj"))?,
            up: t(&n("mlp.up_proj"))?,
            down: t(&n("mlp.down_proj"))?,
        });
    }
    let (final_norm, embed, head) = (t("model.language_model.norm.weight")?, t("model.language_model.embed_tokens.weight")?, t("lm_head.weight")?);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let plain = |x: &[f64], eps: f64| rms_norm(x, &vec![1.0; x.len()], eps);
    let q_scale = if has(Feature::QueryScale) { num("qk_scale_factor") } else { 1.0 };

    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>)>> = vec![Vec::new(); layers];
    let mut out = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let row = &embed[tok as usize * d..(tok as usize + 1) * d];
        let mut h = kept(if has(Feature::EmbedNorm) { plain(row, eps) } else { row.to_vec() });
        for (l, b) in blocks.iter().enumerate() {
            let xn = kept(rms_norm(&h, &b.norms[0], eps));
            let (mut q, mut k, v) = (kept(matvec(&b.q, &xn)), kept(matvec(&b.k, &xn)), kept(matvec(&b.v, &xn)));
            for (x, scale) in q.chunks_mut(hd).map(|x| (x, q_scale)).chain(k.chunks_mut(hd).map(|x| (x, 1.0))) {
                if has(Feature::QkNorm) {
                    x.copy_from_slice(&plain(x, eps));
                }
                x.iter_mut().for_each(|x| *x *= scale);
                x.copy_from_slice(&kept(x.to_vec()));
                if !nope(l) || !has(Feature::Nope) {
                    rope(x, pos, &freqs, 1.0, true);
                    x.copy_from_slice(&kept(x.to_vec()));
                }
            }
            cache[l].push((k, v));
            let first = if full(l) || !has(Feature::Window) { 0 } else { (pos + 1).saturating_sub(int("sliding_window")) };
            let seen = &cache[l][first..];
            let mut a = vec![0f64; hq * hd];
            for head in 0..hq {
                let g = head / (hq / hkv) * hd;
                let s: Vec<f64> = seen
                    .iter()
                    .map(|(k, _)| q[head * hd..(head + 1) * hd].iter().zip(&k[g..g + hd]).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt())
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = s.iter().map(|s| (s - m).exp()).sum();
                for (s, (_, v)) in s.iter().zip(seen) {
                    for i in 0..hd {
                        a[head * hd + i] += (s - m).exp() / z * v[g + i];
                    }
                }
            }
            a = kept(a);
            if has(Feature::Gate) {
                a.iter_mut().zip(matvec(&b.attn_gate, &xn)).for_each(|(a, g)| *a *= sigmoid(g));
            }
            // The output of a sublayer, normalised, onto the residual.
            let add = |h: Vec<f64>, x: Vec<f64>, w: &[f64]| {
                let x = kept(x);
                let x = if has(Feature::PostNorms) { kept(rms_norm(&x, w, post_eps)) } else { x };
                kept(h.iter().zip(x).map(|(h, x)| h + x).collect())
            };
            h = add(h, matvec(&b.o, &kept(a)), &b.norms[1]);
            let xn = kept(rms_norm(&h, &b.norms[2], eps));
            let m = kept(matvec(&b.gate, &xn)).into_iter().zip(matvec(&b.up, &xn)).map(|(g, u)| g * sigmoid(g) * u).collect();
            h = add(h, matvec(&b.down, &kept(m)), &b.norms[3]);
        }
        let (mult, cap) = (if has(Feature::Multiplier) { num("output_multiplier") } else { 1.0 }, num("final_logit_softcapping"));
        let logits = matvec(&head, &kept(rms_norm(&h, &final_norm, eps))).into_iter().map(|z| z * mult);
        out.push(if has(Feature::Softcap) { logits.map(|z| cap * (z / cap).tanh()).collect() } else { logits.collect() });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the model has, the fixture shows: without any one feature the logits of a prompt
    /// longer than the window move by far more than the runtime's error.
    #[test]
    fn every_feature_shows_in_the_logits() {
        let dir = tempfile::tempdir().unwrap();
        let ck = write_checkpoint(dir.path(), 7, Variant::default()).unwrap();
        let tokens: Vec<u32> = (0..24u32).map(|i| 16 + (i * 37 + 11) % 496).collect();
        let want = oracle_logits(&ck, &tokens).unwrap();
        let sd = |l: &[f64]| {
            let mean = l.iter().sum::<f64>() / l.len() as f64;
            (l.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / l.len() as f64).sqrt()
        };
        for f in Feature::ALL {
            let got = Oracle { missing: Some(f), bf16: false }.logits(&ck, &tokens).unwrap();
            let rms = |a: &[f64], b: &[f64]| (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64).sqrt();
            let last = rms(&want[23], &got[23]) / sd(&want[23]);
            eprintln!("without {f:?}: the last logits move by {last:.3} standard deviations");
            assert!(last > 0.1, "{f:?} barely shows: {last}");
        }
    }

    #[test]
    fn the_layer_lists_may_be_left_out() {
        let dir = tempfile::tempdir().unwrap();
        let logits = |v: Variant| oracle_logits(&write_checkpoint(dir.path(), 3, v).unwrap(), &[1, 90, 300, 17]).unwrap();
        assert_eq!(logits(Variant::default()), logits(Variant { implied_layers: true, ..Variant::default() }));
    }
}

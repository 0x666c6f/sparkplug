//! The tiny fixture (WEIGHT_FORMAT.md §10): a seeded, scaled-down checkpoint in the reference
//! model's own format (`params.json`, `tekken.json`, SafeTensors, a CHW25V01 file, a shortlist),
//! so the same inventory and converter produce the `tiny_fixture` artifact (arch `0x8000_0001`).
//! Nothing binary is committed: tests generate it. The dense GQA fixture is [`dense`], the one with
//! Muse-Glimmer's block [`muse`], its INT4 release and the release's drafter [`muse_packed`], and Qwen4
//! MoE's [`qwen4`]. What depends on a width, as the choice of a device kernel does, is tested on artifacts
//! as wide as the released models: [`wide`].
use std::path::{Path, PathBuf};

use base64::Engine as _;
use sparkplug_core::layouts::W25_SIGN_MASK;
use sparkplug_core::numerics::{e4m3_to_f32, f32_to_bf16, f32_to_e4m3, f32_to_f16};
use sparkplug_core::weights::TensorDesc;
use sparkplug_core::RecipeId;

use crate::checksum::{blake3, crc32c};
use crate::convert::safetensors;
use crate::convert::{convert, ConvertOptions, ConvertReport};
use crate::formats::w25::{self, W25Header};
use crate::header::{FileFooter, FileHeader, ALIGN_SECTION, ALIGN_TENSOR};
use crate::reader::Artifact;
use crate::tables::{encode_tensor, SectionEntry, SectionKind};
use crate::FormatError;

pub mod dense;
pub mod muse;
pub mod muse_packed;
pub mod parts;
pub mod qwen4;
pub mod vision;
pub mod wide;

pub const D: usize = 64;
pub const VOCAB: usize = 512;
pub const N_SPECIAL: usize = 16;
pub const PATTERN: &str = "M-*E";
pub const HEADS: usize = 2;
pub const HEAD_DIM: usize = 32;
pub const KV_HEADS: usize = 1;
pub const HIDDEN: usize = 128;
pub const GDP_HEADS: usize = 4;
pub const GDP_DK: usize = 16;
pub const GDP_DV: usize = 8;
pub const GDP_NH: usize = 3;
pub const IDX_HEADS: usize = 2;
pub const IDX_DIM: usize = 16;
pub const IDX_TOPK: usize = 16;
pub const EXPERTS: usize = 8;
pub const TOP_K: usize = 2;
pub const EXPERT_HIDDEN: usize = 128;
pub const EXPERT_LATENT: usize = 64;
pub const SHORTLIST: usize = 256;

/// The Tekken v15 split pattern of the reference tokenizer.
pub const TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub const SPECIALS: [&str; N_SPECIAL] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "<pad>",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[THINK]",
    "[/THINK]",
    "[ARGS]",
];

const CORPUS: &str = "The quick brown fox jumps over the lazy dog. A tiny model reads the text and writes \
the next token, one token at a time. The engine keeps a queue of requests and serves them in order; \
each request owns a slot of state while it runs. When the request is done the slot is released and \
the next request in the queue starts. Tokens are bytes merged by rank: the lower the rank, the earlier \
the merge. Hello world! Hello there, how are you today? I am fine, thank you. Numbers like 12, 345 and \
6789 are split into groups of three digits. The weights are stored in tiles of sixteen rows, and the \
experts are stored one record after another. Spark plugs ignite the mixture in the cylinder; this one \
ignites tokens on a small machine with a large memory. We test the reader, the writer and the engine \
with this fixture so that every format, every section and every alignment rule is exercised.";

/// SplitMix64: a tiny deterministic generator.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x5EED_5EED_5EED_5EED)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Approximately N(0, 1) (Irwin–Hall with 4 terms, rescaled).
    pub fn normal(&mut self) -> f32 {
        let s: f32 = (0..4).map(|_| self.uniform()).sum();
        (s - 2.0) * 1.732_050_8
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
}

struct Tensors {
    list: Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    rng: Rng,
}

impl Tensors {
    fn put(&mut self, name: &str, dtype: &'static str, shape: &[usize], data: Vec<u8>) {
        self.list.push((name.to_string(), dtype, shape.iter().map(|&x| x as u64).collect(), data));
    }
    fn normal(&mut self, name: &str, shape: &[usize], mean: f32, std: f32) {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| mean + std * self.rng.normal()).collect();
        self.put(name, "BF16", shape, bf16_bytes(&v));
    }
    fn matrix(&mut self, name: &str, n: usize, k: usize) {
        self.normal(name, &[n, k], 0.0, 1.0 / (k as f32).sqrt());
    }
    fn norm(&mut self, name: &str, n: usize) {
        self.normal(name, &[n], 1.0, 0.1);
    }
    fn logits(&mut self, prefix: &str) {
        for l in ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"] {
            self.normal(&format!("{prefix}.{l}"), &[3], 0.0, 1.0);
        }
    }
    /// A BF16 weight with an F32 power-of-two `qscale_weight` per (row, 32 columns). `on_grid`
    /// puts every weight on the E4M3 grid times its scale (losslessly convertible).
    fn scaled(&mut self, base: &str, n: usize, k: usize, on_grid: bool) {
        let g = k / 32;
        let mut w = vec![0f32; n * k];
        let mut s = vec![0f32; n * g];
        for r in 0..n {
            for gi in 0..g {
                let e = -8 + (self.rng.next_u64() % 3) as i32;
                let scale = 2f32.powi(e);
                s[r * g + gi] = scale;
                for c in gi * 32..gi * 32 + 32 {
                    let x = self.rng.normal() / (k as f32).sqrt();
                    w[r * k + c] = if on_grid { e4m3_to_f32(f32_to_e4m3((x / scale).clamp(-448.0, 448.0))) * scale } else { x };
                }
            }
        }
        self.put(&format!("{base}.weight"), "BF16", &[n, k], bf16_bytes(&w));
        self.put(&format!("{base}.qscale_weight"), "F32", &[n, g], s.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    fn mxfp4_experts(&mut self, prefix: &str) {
        let (hid, lat) = (EXPERT_HIDDEN, EXPERT_LATENT);
        for e in 0..EXPERTS {
            let x = format!("{prefix}.experts.{e}");
            let codes = |r: &mut Rng, n: usize| (0..n).map(|_| r.next_u64() as u8).collect::<Vec<u8>>();
            let scales = |r: &mut Rng, n: usize| (0..n).map(|_| 118 + (r.next_u64() % 4) as u8).collect::<Vec<u8>>();
            let (a, b) = (codes(&mut self.rng, hid * lat / 2), scales(&mut self.rng, hid * lat / 32));
            self.put(&format!("{x}.w1.weight"), "U8", &[hid, lat / 2], a);
            self.put(&format!("{x}.w1.weight_scale"), "U8", &[hid, lat / 32], b);
            let (a, b) = (codes(&mut self.rng, lat * hid / 2), scales(&mut self.rng, lat * hid / 32));
            self.put(&format!("{x}.w2.weight"), "U8", &[lat, hid / 2], a);
            self.put(&format!("{x}.w2.weight_scale"), "U8", &[lat, hid / 32], b);
        }
    }
    fn dsa(&mut self, a: &str) {
        let q = HEADS * HEAD_DIM;
        let kv = KV_HEADS * HEAD_DIM;
        self.scaled(&format!("{a}.wq"), q, D, true);
        self.scaled(&format!("{a}.wk"), kv, D, true);
        self.scaled(&format!("{a}.wv"), kv, D, true);
        self.scaled(&format!("{a}.wo"), D, q, true);
        // Off the E4M3 grid: exercises the measured (not assumed) LOSSLESS flag.
        self.scaled(&format!("{a}.indexer.wq_b"), IDX_HEADS * IDX_DIM, D, false);
        self.matrix(&format!("{a}.indexer.wk.weight"), IDX_DIM, D);
        self.matrix(&format!("{a}.indexer.weights_proj.weight"), IDX_HEADS, D);
        self.norm(&format!("{a}.indexer.q_input_norm.weight"), D);
        self.normal(&format!("{a}.indexer.q_input_norm.bias"), &[D], 0.0, 0.05);
        self.norm(&format!("{a}.indexer.k_norm.weight"), IDX_DIM);
        self.normal(&format!("{a}.indexer.k_norm.bias"), &[IDX_DIM], 0.0, 0.05);
    }
    fn moe(&mut self, s: &str) {
        self.matrix(&format!("{s}.gate.weight"), EXPERTS, D);
        let b: Vec<u8> = (0..EXPERTS).flat_map(|_| (0.1 * self.rng.normal()).to_le_bytes()).collect();
        self.put(&format!("{s}.router_biases"), "F32", &[EXPERTS], b);
        self.matrix(&format!("{s}.routed_expert_down_proj.weight"), EXPERT_LATENT, D);
        self.norm(&format!("{s}.routed_expert_norm.weight"), EXPERT_LATENT);
        self.matrix(&format!("{s}.routed_expert_up_proj.weight"), D, EXPERT_LATENT);
        self.matrix(&format!("{s}.shared_experts.w1.weight"), EXPERT_HIDDEN, D);
        self.matrix(&format!("{s}.shared_experts.w2.weight"), D, EXPERT_HIDDEN);
        self.norm(&format!("{s}.shortcut_moe_pre_norm.weight"), D);
    }
}

pub fn params_json() -> String {
    serde_json::to_string_pretty(&serde_json::json!({
        "sparkplug_arch": "tiny_fixture",
        "dim": D, "n_layers": PATTERN.len(), "head_dim": HEAD_DIM, "hidden_dim": HIDDEN,
        "n_heads": HEADS, "n_kv_heads": KV_HEADS, "norm_eps": 1e-5, "vocab_size": VOCAB,
        "max_position_embeddings": 4096, "hybrid_layer_pattern": PATTERN,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"topk": IDX_TOPK, "n_heads": IDX_HEADS, "head_dim": IDX_DIM, "norm_eps": 1e-6},
        "moe": {"num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "routed_scale": 2.0,
                "expert_hidden_dim": EXPERT_HIDDEN, "expert_latent_dim": EXPERT_LATENT},
        "gdp": {"n_qk_heads": GDP_HEADS, "n_v_heads": GDP_HEADS, "qk_head_dim": GDP_DK, "v_head_dim": GDP_DV,
                "conv_kernel_size": 4, "num_householder": GDP_NH},
        "mtp": {"n_layers": 1}
    }))
    .unwrap()
}

/// Byte-level BPE training on the embedded corpus: 256 byte tokens, then merges by frequency.
pub fn tiny_vocab() -> Vec<Vec<u8>> {
    let re = fancy_regex::Regex::new(TEKKEN_PATTERN).unwrap();
    let mut pieces: Vec<Vec<Vec<u8>>> = re.find_iter(CORPUS).filter_map(Result::ok).map(|m| m.as_str().bytes().map(|b| vec![b]).collect()).collect();
    let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let want = VOCAB - N_SPECIAL;
    while vocab.len() < want {
        let mut counts: std::collections::BTreeMap<(Vec<u8>, Vec<u8>), usize> = Default::default();
        for p in &pieces {
            for w in p.windows(2) {
                *counts.entry((w[0].clone(), w[1].clone())).or_default() += 1;
            }
        }
        let best =
            counts.into_iter().filter(|((a, b), _)| !vocab.contains(&[a.as_slice(), b.as_slice()].concat())).max_by(|x, y| x.1.cmp(&y.1).then(y.0.cmp(&x.0)));
        let Some(((a, b), _)) = best else { break };
        let merged = [a.as_slice(), b.as_slice()].concat();
        for p in &mut pieces {
            let mut i = 0;
            while i + 1 < p.len() {
                if p[i] == a && p[i + 1] == b {
                    p[i] = merged.clone();
                    p.remove(i + 1);
                }
                i += 1;
            }
        }
        vocab.push(merged);
    }
    // A small corpus may run out of pairs: fill with unused two-letter tokens.
    let mut x = 0usize;
    while vocab.len() < want {
        let t = vec![b'a' + (x / 26) as u8 % 26, b'a' + (x % 26) as u8];
        if !vocab.contains(&t) {
            vocab.push(t);
        }
        x += 1;
    }
    vocab
}

pub fn tekken_json() -> String {
    tekken_json_with(&SPECIALS)
}

/// The tokenizer with these special tokens, and the text tokens that the vocabulary then has room for.
fn tekken_json_with(specials: &[&str]) -> String {
    let words = VOCAB - specials.len();
    let b64 = base64::engine::general_purpose::STANDARD;
    let vocab: Vec<serde_json::Value> = tiny_vocab()
        .iter()
        .take(words)
        .enumerate()
        .map(|(i, t)| serde_json::json!({"rank": i, "token_bytes": b64.encode(t), "token_str": String::from_utf8(t.clone()).ok()}))
        .collect();
    let specials: Vec<serde_json::Value> =
        specials.iter().enumerate().map(|(i, s)| serde_json::json!({"rank": i, "token_str": s, "is_control": true})).collect();
    serde_json::to_string(&serde_json::json!({
        "config": {"pattern": TEKKEN_PATTERN, "num_vocab_tokens": words, "default_vocab_size": VOCAB,
                   "default_num_special_tokens": specials.len(), "version": "v15"},
        "vocab": vocab,
        "special_tokens": specials,
    }))
    .unwrap()
}

#[derive(Debug, Clone)]
pub struct TinyPaths {
    pub checkpoint: PathBuf,
    pub w25: PathBuf,
    pub shortlist: PathBuf,
}

/// Writes the tiny checkpoint, W25 file and shortlist under `dir`.
pub fn write_checkpoint(dir: &Path, seed: u64) -> Result<TinyPaths, FormatError> {
    let ck = dir.join("tiny-ckpt");
    std::fs::create_dir_all(&ck).map_err(|e| FormatError::io(ck.display(), e))?;
    let mut t = Tensors { list: Vec::new(), rng: Rng::new(seed) };
    let (q, k, v, o) = (GDP_HEADS * GDP_DK, GDP_HEADS * GDP_NH * GDP_DK, GDP_HEADS * GDP_NH * GDP_DV, GDP_HEADS * GDP_DV);
    // Block 0: GDP mixer (sublayer 0) + dense MLP (sublayer 1).
    t.norm("layers.0.attention_norm.weight", D);
    t.logits("layers.0.attention_connection");
    for (n, rows) in [("wq", q), ("wk", k), ("wv", v), ("wo_gate", o)] {
        t.matrix(&format!("layers.0.attention.{n}.weight"), rows, D);
    }
    t.matrix("layers.0.attention.w_decay.weight", GDP_HEADS, D);
    t.matrix("layers.0.attention.w_beta.weight", GDP_HEADS * GDP_NH, D);
    for (n, rows) in [("q", q), ("k", k), ("v", v)] {
        t.normal(&format!("layers.0.attention.{n}_conv1d.weight"), &[rows, 4], 0.0, 0.5);
    }
    let a_log: Vec<f32> = (0..GDP_HEADS).map(|i| ((i + 1) as f32 * 2.0).ln()).collect();
    t.put("layers.0.attention.decay.A_log", "BF16", &[GDP_HEADS], bf16_bytes(&a_log));
    t.normal("layers.0.attention.decay.dt_bias", &[GDP_HEADS], -1.0, 0.3);
    t.norm("layers.0.attention.o_norm.weight", o);
    t.matrix("layers.0.attention.wo.weight", D, o);
    t.norm("layers.1.ffn_norm.weight", D);
    t.logits("layers.1.ffn_connection");
    t.matrix("layers.1.ffn.ffn.w1.weight", HIDDEN, D);
    t.matrix("layers.1.ffn.ffn.w2.weight", D, HIDDEN);
    // Block 1: DSA mixer (sublayer 2) + latent MoE (stored under sublayer 2).
    t.norm("layers.2.attention_norm.weight", D);
    t.logits("layers.2.attention_connection");
    t.dsa("layers.2.attention");
    t.norm("layers.2.ffn_norm.weight", D);
    t.logits("layers.2.ffn_connection");
    t.moe("layers.2");
    t.normal("layers.2.shortcut_moe_reader.read_logit", &[3], 0.0, 1.0);
    t.mxfp4_experts("layers.2");
    // Model-wide tensors.
    t.norm("norm.weight", D);
    t.normal("wide_residual_readout.read_logit", &[3], 0.0, 1.0);
    t.matrix("output.weight", VOCAB, D);
    t.normal("tok_embeddings.weight", &[VOCAB, D], 0.0, 1.0);
    // MTP.
    for n in ["mtp_norm_e", "mtp_norm_h", "mtp_norm"] {
        t.norm(&format!("{n}.weight"), D);
    }
    t.matrix("mtp_linear.weight", D, 2 * D);
    for n in ["attention_norm", "ffn_norm"] {
        t.norm(&format!("mtp_layers.0.{n}.weight"), D);
    }
    t.dsa("mtp_layers.0.attention");
    t.moe("mtp_layers.0");
    t.mxfp4_experts("mtp_layers.0");

    let st = ck.join("consolidated-00001-of-00001.safetensors");
    let w = |p: &Path, b: &[u8]| std::fs::write(p, b).map_err(|e| FormatError::io(p.display(), e));
    w(&st, &safetensors::encode(&t.list))?;
    w(&ck.join("params.json"), params_json().as_bytes())?;
    w(&ck.join("tekken.json"), tekken_json().as_bytes())?;

    // CHW25V01 with one layer (the MoE of block 1, sublayer 2).
    let h = W25Header {
        version: 1,
        num_layers: 1,
        num_experts: EXPERTS as u32,
        n_mid: EXPERT_HIDDEN as u32,
        k_lat: EXPERT_LATENT as u32,
        group_size: 64,
        sign_mask: W25_SIGN_MASK,
        avg_bpw: 2.25,
    };
    let g = h.geom();
    let (so, rec) = g.w25_sub_offsets();
    let mut recs = Vec::with_capacity(EXPERTS * rec as usize);
    for _ in 0..EXPERTS {
        let mut r = vec![0u8; rec as usize];
        for (i, b) in r.iter_mut().enumerate() {
            let i = i as u64;
            let in_scales = (so[1]..so[2]).contains(&i) || i >= so[3];
            if !in_scales {
                *b = t.rng.next_u64() as u8;
            }
        }
        for range in [(so[1], so[2]), (so[3], rec)] {
            for o in (range.0..range.1).step_by(2) {
                let s = f32_to_f16(0.02 + 0.04 * t.rng.uniform()).to_le_bytes();
                r[o as usize..o as usize + 2].copy_from_slice(&s);
            }
        }
        recs.extend_from_slice(&r);
    }
    let w25p = dir.join("tiny-w25.bin");
    w(&w25p, &w25::encode_file(&h, &[(2, recs)]))?;

    // Shortlist: 256 strictly increasing regular-token ids.
    let mut ids: Vec<u32> = (N_SPECIAL as u32..VOCAB as u32).collect();
    while ids.len() > SHORTLIST {
        let i = (t.rng.next_u64() % ids.len() as u64) as usize;
        ids.remove(i);
    }
    let slp = dir.join("tiny-shortlist.json");
    w(&slp, serde_json::to_string(&ids).unwrap().as_bytes())?;
    Ok(TinyPaths { checkpoint: ck, w25: w25p, shortlist: slp })
}

/// Generates the fixture under `dir` and converts it (reproducible, verified).
pub fn build_artifact(dir: &Path, seed: u64, recipe: RecipeId) -> Result<(TinyPaths, ConvertReport), FormatError> {
    let paths = write_checkpoint(dir, seed)?;
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.join(format!("tiny-{}.splug", recipe.name())));
    o.w25 = (recipe == RecipeId::W25_INT4_MXFP8).then(|| paths.w25.clone());
    o.shortlist = Some(paths.shortlist.clone());
    o.recipe = recipe;
    o.reproducible = true;
    o.force = true;
    o.threads = Some(2);
    let report = convert(&o)?;
    Ok((paths, report))
}

/// How [`inflate`] scales an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scale {
    /// The `payload_offset` to reach (rounded up to 2 MiB): `META_TOKENIZER_JSON` is padded with
    /// spaces until the index region `[4096, payload_offset)` is that large. The reference
    /// artifact's is 37,748,736.
    pub index_bytes: u64,
    /// Tensor-less `EXPERTS` sections of zeros appended after the payload.
    pub extra_sections: u32,
    /// Bytes of each (rounded up to 2 MiB). The reference artifact's expert sections are 0.9 GB.
    pub extra_section_bytes: u64,
    /// Write pseudo-random bytes into the extra sections instead of leaving holes, so that a cold
    /// load reads real disk blocks.
    pub materialize: bool,
}

/// The block an extra section repeats: zeros (a hole in the file), or seeded noise.
fn filler(materialize: bool) -> Vec<u8> {
    let mut buf = vec![0u8; 8 << 20];
    if materialize {
        let mut rng = Rng::new(0x5CA1E);
        for w in buf.chunks_exact_mut(8) {
            w.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
    }
    buf
}

/// BLAKE3 of `n` bytes of `block` repeated.
fn repeated_digest(block: &[u8], n: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let mut left = n;
    while left > 0 {
        let k = left.min(block.len() as u64) as usize;
        h.update_rayon(&block[..k]);
        left -= k as u64;
    }
    *h.finalize().as_bytes()
}

/// Writes at `dst` a scaled copy of the (small) artifact `src`, for measuring the load path at
/// the reference artifact's sizes without its weights: the same tensors and metadata, a larger
/// index region and extra payload sections. The result is a conforming artifact (`verify` accepts
/// it) that the same engine serves. Unless `scale.materialize`, the extra sections are holes in
/// a sparse file: populating them instantiates page cache but reads no disk block. Like the
/// converter, this leaves `dst` out of the page cache. Returns the file size.
pub fn inflate(src: &Path, dst: &Path, scale: Scale) -> Result<u64, FormatError> {
    use std::os::unix::fs::FileExt;
    let up = |x: u64, a: u64| x.div_ceil(a) * a;
    let page = ALIGN_TENSOR;
    let (art, _) = Artifact::open(src)?;
    let bytes = std::fs::read(src).map_err(|e| FormatError::io(src.display(), e))?;
    let h = &art.header;
    let is_meta = |s: &SectionEntry| s.kind().is_some_and(|k| k.is_meta());

    // The index: section table, tensor table, string table, then the blobs, each on a page.
    let n_sections = art.sections.len() + scale.extra_sections as usize;
    let section_table_offset = page;
    let tensor_table_offset = section_table_offset + up(n_sections as u64 * 64, page);
    let string_table_offset = tensor_table_offset + up(art.tensors.len() as u64 * 128, page);
    let (mut strings, mut name_offs) = (Vec::new(), Vec::new());
    for t in &art.tensors {
        name_offs.push(strings.len() as u32);
        strings.extend_from_slice(t.name.as_bytes());
        strings.push(0);
    }
    let string_table_bytes = up(strings.len() as u64, page);
    let lay = |pad: u64| {
        let mut off = string_table_offset + string_table_bytes;
        let mut blobs = vec![];
        for (i, s) in art.sections.iter().enumerate().filter(|(_, s)| is_meta(s)) {
            let mut b = bytes[s.offset as usize..(s.offset + s.bytes) as usize].to_vec();
            if s.kind() == Some(SectionKind::MetaTokenizerJson) {
                b.resize(b.len() + pad as usize, b' ');
            }
            let at = off;
            off = up(off + b.len() as u64, page);
            blobs.push((i, at, b));
        }
        (blobs, off)
    };
    let (_, unpadded_end) = lay(0);
    let payload_offset = up(scale.index_bytes.max(unpadded_end), ALIGN_SECTION);
    let (blobs, index_used) = lay((payload_offset - unpadded_end) / page * page);

    // Sections: the source's, payload moved by a multiple of 2 MiB, then the extra ones.
    let delta = payload_offset - h.payload_offset;
    let payload_end = art.sections.iter().filter(|s| !is_meta(s)).map(|s| s.offset + s.bytes).max().unwrap_or(h.payload_offset);
    let mut sections: Vec<SectionEntry> = art
        .sections
        .iter()
        .enumerate()
        .map(|(i, s)| match blobs.iter().find(|(j, _, _)| *j == i) {
            Some((_, at, b)) => SectionEntry { offset: *at, bytes: b.len() as u64, crc32c: crc32c(b), blake3: blake3(b), ..s.clone() },
            None => SectionEntry { offset: s.offset + delta, ..s.clone() },
        })
        .collect();
    let extra_bytes = up(scale.extra_section_bytes, ALIGN_SECTION);
    let block = filler(scale.materialize);
    let extra_digest = if scale.extra_sections > 0 { repeated_digest(&block, extra_bytes) } else { [0; 32] };
    let extra_offset = up(payload_end + delta, ALIGN_SECTION);
    let mut off = extra_offset;
    for j in 0..scale.extra_sections {
        sections.push(SectionEntry {
            kind: SectionKind::Experts as u32,
            index: 1000 + j,
            offset: off,
            bytes: extra_bytes,
            crc32c: 0,
            flags: 0,
            blake3: extra_digest,
        });
        off += extra_bytes;
    }
    let footer_offset = up(off.max(payload_end + delta), page);
    let file_bytes = footer_offset + page;

    let mut index = vec![0u8; (payload_offset - page) as usize];
    let at = |o: u64| (o - page) as usize;
    for (i, e) in sections.iter().enumerate() {
        index[at(section_table_offset) + 64 * i..][..64].copy_from_slice(&e.encode());
    }
    for (i, t) in art.tensors.iter().enumerate() {
        let moved = TensorDesc { offset: t.offset + delta, ..t.clone() };
        index[at(tensor_table_offset) + 128 * i..][..128].copy_from_slice(&encode_tensor(&moved, name_offs[i]));
    }
    index[at(string_table_offset)..][..strings.len()].copy_from_slice(&strings);
    for (_, o, b) in &blobs {
        index[at(*o)..][..b.len()].copy_from_slice(b);
    }
    let digests: Vec<u8> = sections.iter().filter(|s| s.kind().is_some_and(|k| !k.is_meta())).flat_map(|s| s.blake3).collect();
    let payload_blake3 = blake3(&digests);
    let header = FileHeader {
        file_bytes,
        section_table_offset,
        section_count: sections.len() as u32,
        tensor_table_offset,
        string_table_offset,
        string_table_bytes,
        payload_offset,
        index_used_bytes: index_used,
        index_blake3: blake3(&index),
        payload_blake3,
        uuid: payload_blake3[..16].try_into().unwrap(),
        footer_offset,
        header_crc32c: 0,
        ..h.clone()
    };
    let hb = header.encode();
    let footer = FileFooter { file_bytes, header_crc32c: u32::from_le_bytes(hb[252..256].try_into().unwrap()), payload_blake3 };

    let io = |e: std::io::Error| FormatError::io(dst.display(), e);
    let file = std::fs::File::create(dst).map_err(io)?;
    file.set_len(file_bytes).map_err(io)?;
    file.write_all_at(&index, page).map_err(io)?;
    file.write_all_at(&bytes[h.payload_offset as usize..payload_end as usize], payload_offset).map_err(io)?;
    if scale.materialize {
        for j in 0..scale.extra_sections as u64 {
            let mut done = 0u64;
            while done < extra_bytes {
                let k = (extra_bytes - done).min(block.len() as u64) as usize;
                file.write_all_at(&block[..k], extra_offset + j * extra_bytes + done).map_err(io)?;
                done += k as u64;
            }
        }
    }
    file.write_all_at(&footer.encode(), footer_offset).map_err(io)?;
    file.write_all_at(&hb, 0).map_err(io)?;
    file.sync_all().map_err(io)?;
    crate::pagecache::drop_file(&file);
    Ok(file_bytes)
}

/// An artifact taken apart to be changed and sealed again. Every checksum of the result agrees with
/// what it holds, so only a check of the content itself can object to the change: what a converter
/// with a bug writes, not what a damaged disk returns.
#[derive(Debug, Clone)]
pub struct Unsealed {
    pub header: FileHeader,
    pub sections: Vec<SectionEntry>,
    pub tensors: Vec<TensorDesc>,
    /// The whole file. Payload and metadata are changed here, in place.
    pub bytes: Vec<u8>,
}

impl Unsealed {
    pub fn read(path: &Path) -> Result<Unsealed, FormatError> {
        let (art, _) = Artifact::open(path)?;
        let bytes = std::fs::read(path).map_err(|e| FormatError::io(path.display(), e))?;
        Ok(Unsealed { header: art.header, sections: art.sections, tensors: art.tensors, bytes })
    }

    /// The descriptor of a tensor. Panics if there is none of this name, as the methods below do.
    pub fn tensor(&mut self, name: &str) -> &mut TensorDesc {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// The stored bytes of a tensor.
    pub fn data(&mut self, name: &str) -> &mut [u8] {
        let (at, n) = (self.tensor(name).offset as usize, self.tensor(name).bytes as usize);
        &mut self.bytes[at..at + n]
    }

    /// Drops a tensor; its bytes become padding.
    pub fn remove(&mut self, name: &str) {
        self.data(name).fill(0);
        self.tensors.retain(|t| t.name != name);
    }

    /// The file with its tables written where they were, and every checksum computed anew.
    pub fn seal(mut self) -> Vec<u8> {
        let (b, h) = (&mut self.bytes, &mut self.header);
        (h.section_count, h.tensor_count) = (self.sections.len() as u32, self.tensors.len() as u32);
        let blobs = self.sections.iter().map(|s| s.offset).min().unwrap_or(h.payload_offset);
        b[h.section_table_offset as usize..blobs as usize].fill(0);
        for t in &mut self.tensors {
            t.crc32c = crc32c(&b[t.offset as usize..(t.offset + t.bytes) as usize]);
        }
        let mut digests = Vec::new();
        for s in &mut self.sections {
            let content = &b[s.offset as usize..(s.offset + s.bytes) as usize];
            s.blake3 = blake3(content);
            match s.kind() {
                Some(k) if k.is_meta() => s.crc32c = crc32c(content),
                Some(_) => digests.extend_from_slice(&s.blake3),
                None => {}
            }
        }
        for (i, s) in self.sections.iter().enumerate() {
            b[h.section_table_offset as usize + 64 * i..][..64].copy_from_slice(&s.encode());
        }
        let mut name = 0;
        for (i, t) in self.tensors.iter().enumerate() {
            b[h.tensor_table_offset as usize + 128 * i..][..128].copy_from_slice(&encode_tensor(t, name as u32));
            b[h.string_table_offset as usize + name..][..t.name.len()].copy_from_slice(t.name.as_bytes());
            name += t.name.len() + 1;
        }
        let ends = [
            (h.section_table_offset as usize + 64 * self.sections.len(), h.tensor_table_offset),
            (h.tensor_table_offset as usize + 128 * self.tensors.len(), h.string_table_offset),
            (h.string_table_offset as usize + name, h.string_table_offset + h.string_table_bytes),
        ];
        assert!(ends.iter().all(|&(end, room)| end as u64 <= room), "the changed tables do not fit where the old ones were");
        h.payload_blake3 = blake3(&digests);
        h.index_blake3 = blake3(&b[4096..h.payload_offset as usize]);
        let head = h.encode();
        b[..256].copy_from_slice(&head);
        let footer =
            FileFooter { file_bytes: h.file_bytes, header_crc32c: u32::from_le_bytes(head[252..].try_into().unwrap()), payload_blake3: h.payload_blake3 };
        b[h.footer_offset as usize..][..64].copy_from_slice(&footer.encode());
        self.bytes
    }
}

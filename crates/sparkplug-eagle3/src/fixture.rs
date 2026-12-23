//! Synthetic drafters and base artifacts, for tests and tools (what `sparkplug_format::fixture` is
//! to the converter): drafter tensors under the HF names in the published SafeTensors layout, the
//! `params.json` of an [`Eagle3Arch`], and a `.splug` base holding every MTP tensor the engine
//! binds, in the converter's formats and order.
use std::collections::HashMap;

use sparkplug_core::layouts::{int4_stride, mxfp8_stride};
use sparkplug_core::numerics::{f32_to_bf16_bytes, round_bf16};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole, LAYER_GLOBAL};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::convert::inventory::{self, Dims, SecKey};
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::{int4, mxfp8};
use sparkplug_format::header::{FLAG_HAS_MTP, FLAG_HAS_TOKTAB};
use sparkplug_format::image::{desc, ImageBuilder};
use sparkplug_format::tables::{SectionKind, SECTION_HOT, SECTION_OPTIONAL};

use crate::arch::Eagle3Arch;
use crate::inventory::{file_layout_of, hf_tensors_of, reference_qscale, DrafterKind, Dtype};
use crate::splug::{convert_with, Converted, FcFormat, Formats, Precision};

/// The `__metadata__` of the published stock file (`eagle3_v7_stock_wild_full3600.safetensors`,
/// read from its header at revision `5d434e03…`).
pub const V7_STOCK_METADATA: [(&str, &str); 16] = [
    ("base_model", "NemoChonk-Nano-95B-A7B-Preview"),
    ("ce_weight", "0.35"),
    ("cos_weight", "0.05"),
    ("epoch", "3"),
    ("kl_weight", "0.65"),
    ("method", "eagle3_v7_3tap_hass_onpolicy"),
    ("n_taps", "3"),
    ("opt_step", "642"),
    ("ss_prob", "0.25"),
    ("step_weights", "[1.0, 0.95, 0.9, 0.65, 0.45]"),
    ("use_3tap", "True"),
    ("val_E_L_K3", "2.3272"),
    ("val_E_L_K4", "2.5140"),
    ("val_E_L_K5", "2.6473"),
    ("val_alpha", "[0.6439, 0.5748, 0.5426, 0.5186, 0.5034]"),
    ("version", "v7"),
];

/// [`Eagle3Arch::tiny`] with the vocabulary of `sparkplug_format::fixture` (512 tokens, so the
/// fixture tokenizer fits) and a shortlist of 256 rows (the converter's multiple).
pub fn tiny() -> Eagle3Arch {
    Eagle3Arch { vocab: sparkplug_format::fixture::VOCAB, shortlist: 256, ..Eagle3Arch::tiny() }
}

/// HF drafter values for `a`: BF16 values (norms near 1, matrices N(0, 1/k)), and each
/// `qscale_weight` the reference exporter's scale of its group ([`reference_qscale`]).
pub fn drafter(a: &Eagle3Arch, kind: DrafterKind, seed: u64) -> HashMap<String, Vec<f32>> {
    let mut rng = Rng::new(seed);
    let inv = hf_tensors_of(a, kind);
    let mut m = HashMap::new();
    for t in inv.iter().filter(|t| t.dtype == Dtype::Bf16) {
        let n: usize = t.shape.iter().product();
        let v: Vec<f32> = if t.shape.len() == 1 {
            (0..n).map(|_| round_bf16(1.0 + 0.1 * rng.normal())).collect()
        } else {
            let s = 1.0 / (t.shape[1] as f32).sqrt();
            (0..n).map(|_| round_bf16(s * rng.normal())).collect()
        };
        m.insert(t.name.clone(), v);
    }
    for t in inv.iter().filter(|t| t.dtype == Dtype::F32) {
        let w = &m[&t.name.replace(".qscale_weight", ".weight")];
        let s = w.chunks(32).map(|g| reference_qscale(g.iter().fold(0f32, |x, v| x.max(v.abs())))).collect();
        m.insert(t.name.clone(), s);
    }
    m
}

/// A drafter file: `values` in the published layout (F32 tensors first, then BF16, names in
/// byte order), the header padded with spaces to 8 bytes as the `safetensors` serializer does.
pub fn safetensors(a: &Eagle3Arch, kind: DrafterKind, values: &HashMap<String, Vec<f32>>, meta: &[(&str, &str)]) -> Vec<u8> {
    let lay = file_layout_of(a, kind);
    let mut h = serde_json::Map::new();
    if !meta.is_empty() {
        let m: serde_json::Map<String, serde_json::Value> = meta.iter().map(|(k, v)| (k.to_string(), serde_json::Value::from(*v))).collect();
        h.insert("__metadata__".into(), serde_json::Value::Object(m));
    }
    for (t, b, e) in &lay {
        h.insert(t.name.clone(), serde_json::json!({"dtype": t.dtype.name(), "shape": t.shape, "data_offsets": [b, e]}));
    }
    let mut json = serde_json::to_vec(&h).unwrap();
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend(json);
    for (t, _, _) in &lay {
        let v = &values[&t.name];
        match t.dtype {
            Dtype::Bf16 => out.extend(f32_to_bf16_bytes(v)),
            Dtype::F32 => out.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        }
    }
    out
}

/// The `params.json` of an artifact with `a`'s dimensions and `n_layers` DSA + MoE blocks (or
/// `pattern`), with every key `Dims::from_params` and the engine's `HybridDims` read.
pub fn params_json(a: &Eagle3Arch, arch: ArchId, pattern: Option<&str>) -> String {
    let p = pattern.map_or_else(|| "*E".repeat(a.n_layers as usize), str::to_string);
    serde_json::to_string_pretty(&serde_json::json!({
        "sparkplug_arch": if arch == ArchId::TINY_FIXTURE { "tiny_fixture" } else { "nemochonk_nano" },
        "dim": a.d_model, "n_layers": p.chars().count(), "head_dim": a.head_dim, "hidden_dim": 2 * a.d_model,
        "n_heads": a.heads, "n_kv_heads": 1, "norm_eps": a.eps, "vocab_size": a.vocab,
        "max_position_embeddings": 4096, "hybrid_layer_pattern": p,
        "squared_relu_tanh_clamp_scale": a.clamp,
        "dsa": {"topk": a.idx_topk, "n_heads": a.idx_heads, "head_dim": a.idx_dim, "norm_eps": 1e-6},
        "moe": {"num_experts": a.experts, "num_experts_per_tok": a.top_k, "routed_scale": a.routed_scale,
                "expert_hidden_dim": a.shared_hidden, "expert_latent_dim": a.expert.k_lat},
        "gdp": {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 8, "conv_kernel_size": 4, "num_householder": 3},
        "mtp": {"n_layers": 1}
    }))
    .unwrap()
}

fn tiled(mut d: TensorDesc, stride: u64, so: [u64; 4]) -> TensorDesc {
    d.stride_bytes = stride;
    d.sub_offsets = so;
    d.group = 32;
    d.tile_rows = 16;
    d
}

fn int4_tensor(name: &str, role: TensorRole, layer: u16, w: &[f32], n: usize, k: usize) -> (TensorDesc, Vec<u8>) {
    let bytes = int4::pack(&int4::quantize(w, n, k));
    let d = desc(name, role as u16, layer, TensorFormat::Int4G32T16 as u16, &[n as u32, k as u32], bytes.len() as u64);
    (tiled(d, int4_stride(k as u64), int4::sub_offsets(k as u64)), bytes)
}

fn mxfp8_tensor(name: &str, role: TensorRole, layer: u16, w: &[f32], n: usize, k: usize) -> (TensorDesc, Vec<u8>) {
    let bytes = mxfp8::pack(&mxfp8::online(w, n, k));
    let d = desc(name, role as u16, layer, TensorFormat::Mxfp8T16 as u16, &[n as u32, k as u32], bytes.len() as u64);
    (tiled(d, mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64)), bytes)
}

fn raw(name: &str, role: TensorRole, layer: u16, format: TensorFormat, shape: &[usize], bytes: Vec<u8>) -> (TensorDesc, Vec<u8>) {
    let shape: Vec<u32> = shape.iter().map(|&s| s as u32).collect();
    let mut d = desc(name, role as u16, layer, format as u16, &shape, bytes.len() as u64);
    d.stride_bytes = bytes.len() as u64 / if shape.len() > 1 { shape[0] as u64 } else { 1 };
    (d, bytes)
}

fn bf16(name: &str, role: TensorRole, layer: u16, shape: &[usize], v: &[f32]) -> (TensorDesc, Vec<u8>) {
    raw(name, role, layer, TensorFormat::RawBf16, shape, f32_to_bf16_bytes(v))
}

fn experts(name: &str, layer: u16, a: &Eagle3Arch, rng: &mut Rng) -> (TensorDesc, Vec<u8>) {
    let g = a.expert;
    let mut bytes = Vec::new();
    for _ in 0..a.experts {
        bytes.extend((0..g.n_mid * g.k_lat / 2).map(|_| rng.next_u64() as u8));
        bytes.extend((0..g.n_mid * g.k_lat / 32).map(|_| 117 + (rng.next_u64() % 3) as u8));
        bytes.extend((0..g.k_lat * g.n_mid / 2).map(|_| rng.next_u64() as u8));
        bytes.extend((0..g.k_lat * g.n_mid / 32).map(|_| 116 + (rng.next_u64() % 4) as u8));
    }
    let (so, stride) = g.mxfp4_sub_offsets();
    let mut d =
        desc(name, TensorRole::MoeExperts as u16, layer, TensorFormat::Mxfp4 as u16, &[a.experts as u32, g.n_mid as u32, g.k_lat as u32], bytes.len() as u64);
    d.stride_bytes = stride;
    d.sub_offsets = so;
    d.group = 32;
    (d, bytes)
}

/// A base artifact for `a`, `seed`-determined: `TRUNK` (a norm per block), `HEAD` (the INT4 LM
/// head), `MTP` (the drafter block of a plain synthetic drafter, converted as the converter does,
/// with the indexer, router biases, shortlisted draft head, shortlist and MXFP4 experts), `EMBED`
/// and block 1's `EXPERTS`; every other tensor of the inventory, all zero; `META_PARAMS`, a
/// provenance record, and the fixture tokenizer when the vocabulary is the fixture's. `verify`
/// accepts it. For small shapes only: with NemoChonk-Nano's it would be 72 GB.
pub fn base_artifact(a: &Eagle3Arch, arch: ArchId, seed: u64) -> Vec<u8> {
    build_base(a, arch, seed, true)
}

/// [`base_artifact`] without the tensors that are all zero, and with routed experts as narrow as
/// `a` has them, whatever `META_PARAMS` calls for. It is a base for a graft with
/// `GraftOptions::verify` off: `verify` and the engine refuse it, and what is grafted onto it
/// (WEIGHT_FORMAT.md §9 rule 8).
pub fn partial_base_artifact(a: &Eagle3Arch, arch: ArchId, seed: u64) -> Vec<u8> {
    build_base(a, arch, seed, false)
}

fn build_base(a: &Eagle3Arch, arch: ArchId, seed: u64, complete: bool) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let (d, l) = (a.d_model, a.mtp_layer());
    let normal = |rng: &mut Rng, n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| round_bf16(s * rng.normal())).collect() };
    let own: Vec<Converted> = convert_with(
        a,
        Formats { precision: Precision::Production, fc: FcFormat::Int4, kind: DrafterKind::Plain },
        &drafter(a, DrafterKind::Plain, seed ^ 0xBA5E),
    )
    .expect("a synthetic drafter converts");
    let conv = |name: &str| -> (TensorDesc, Vec<u8>) {
        let c = own.iter().find(|c| c.desc.name == name).unwrap();
        (c.desc.clone(), c.bytes.clone())
    };

    let mut b = ImageBuilder::new(arch, RecipeId::MXFP4);
    let mut flags = FLAG_HAS_MTP;
    b.meta(SectionKind::MetaParams, params_json(a, arch, None).into_bytes()).unwrap();
    if a.vocab == sparkplug_format::fixture::VOCAB {
        let json = sparkplug_format::fixture::tekken_json().into_bytes();
        let tab = sparkplug_format::TokTab::from_tekken_json(&json).unwrap().encode();
        b.meta(SectionKind::MetaTokenizerJson, json).unwrap();
        b.meta(SectionKind::MetaTokTab, tab).unwrap();
        flags |= FLAG_HAS_TOKTAB;
    }
    let mut tensors: Vec<(usize, (TensorDesc, Vec<u8>))> = Vec::new();

    let trunk = b.section(SectionKind::Trunk, 0, SECTION_HOT).unwrap();
    for i in 0..a.n_layers {
        let v: Vec<f32> = (0..d).map(|_| round_bf16(1.0 + 0.1 * rng.normal())).collect();
        tensors.push((trunk, bf16(&format!("blk.{i}.mixer_norm"), TensorRole::ResidMixerNorm, i, &[d], &v)));
    }
    let head_w = normal(&mut rng, a.vocab * d, 1.0 / (d as f32).sqrt());
    let head = b.section(SectionKind::Head, 0, SECTION_HOT).unwrap();
    tensors.push((head, int4_tensor("head.lm", TensorRole::HeadInt4, LAYER_GLOBAL, &head_w, a.vocab, d)));

    let mtp = b.section(SectionKind::Mtp, 0, SECTION_HOT | SECTION_OPTIONAL).unwrap();
    let mut ids: Vec<u32> = (0..a.vocab as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, rng.next_u64() as usize % (i + 1));
    }
    ids.truncate(a.shortlist);
    ids.sort_unstable();
    let rows: Vec<f32> = ids.iter().flat_map(|&r| head_w[r as usize * d..(r as usize + 1) * d].to_vec()).collect();
    let (ih, idim) = (a.idx_heads * a.idx_dim, a.idx_dim);
    let bias: Vec<u8> = (0..a.experts).flat_map(|_| (0.05 * rng.normal()).to_le_bytes()).collect();
    let idx_wq = normal(&mut rng, ih * d, 1.0 / (d as f32).sqrt());
    let idx_wkwp = normal(&mut rng, (idim + a.idx_heads) * d, 1.0 / (d as f32).sqrt());
    let idx_norms = normal(&mut rng, 2 * (d + idim), 1.0);
    // The converter's MTP order (`convert/inventory.rs`).
    for t in [
        conv("mtp.norms"),
        conv("mtp.eagle"),
        conv("mtp.dsa.qkv_proj"),
        conv("mtp.dsa.o_proj"),
        mxfp8_tensor("mtp.dsa.indexer.wq_b", TensorRole::DsaIdxWq, l, &idx_wq, ih, d),
        bf16("mtp.dsa.indexer.wk_wp", TensorRole::DsaIdxWkWp, l, &[idim + a.idx_heads, d], &idx_wkwp),
        bf16("mtp.dsa.indexer.norms", TensorRole::MtpIdxNorms, l, &[2, d + idim], &idx_norms),
        conv("mtp.moe.gate"),
        raw("mtp.moe.router_biases", TensorRole::MoeRouterBias, l, TensorFormat::RawF32, &[a.experts], bias),
        conv("mtp.moe.latent_down"),
        conv("mtp.moe.latent_norm"),
        conv("mtp.moe.latent_up"),
        conv("mtp.moe.shared.w1"),
        conv("mtp.moe.shared.w2"),
        int4_tensor("mtp.draft_head", TensorRole::MtpDraftHead, l, &rows, a.shortlist, d),
        raw("mtp.shortlist_ids", TensorRole::MtpShortlistIds, l, TensorFormat::RawU32, &[a.shortlist], ids.iter().flat_map(|v| v.to_le_bytes()).collect()),
        experts("mtp.moe.experts", l, a, &mut rng),
    ] {
        tensors.push((mtp, t));
    }
    let embed = b.section(SectionKind::Embed, 0, 0).unwrap();
    let e = normal(&mut rng, a.vocab * d, 1.0);
    tensors.push((embed, bf16("embed.tok", TensorRole::EmbedTok, LAYER_GLOBAL, &[a.vocab, d], &e)));
    let ex = b.section(SectionKind::Experts, 1, 0).unwrap();
    tensors.push((ex, experts("blk.1.moe.experts", 1, a, &mut rng)));

    // The rest of what the inventory calls for (WEIGHT_FORMAT.md §9 rule 8), all zero.
    let dims = Dims::from_params(params_json(a, arch, None).as_bytes()).unwrap();
    let mut sections = vec![(SecKey::Trunk, trunk), (SecKey::Head, head), (SecKey::Mtp, mtp), (SecKey::Embed, embed), (SecKey::Experts(1), ex)];
    let planned = if complete { inventory::tensors(&dims, RecipeId::MXFP4, Some(a.shortlist as u64), None).unwrap() } else { Vec::new() };
    for p in planned {
        let made = tensors.iter().any(|(_, (t, _))| (t.role, t.layer) == (p.role as u16, p.layer));
        if made || matches!(p.role, TensorRole::HeadQ2Codes | TensorRole::HeadQ2Params) {
            continue;
        }
        let known = sections.iter().find(|(key, _)| *key == p.section).map(|&(_, s)| s);
        let section = known.unwrap_or_else(|| {
            let (kind, index) = p.section.kind_and_index();
            sections.push((p.section, b.section(kind, index, 0).unwrap()));
            sections[sections.len() - 1].1
        });
        let mut d = desc(&p.name, p.role as u16, p.layer, p.format as u16, &p.shape, p.bytes);
        (d.stride_bytes, d.sub_offsets, d.group, d.tile_rows, d.aux) = (p.stride, p.sub_offsets, p.group, p.tile_rows, p.aux);
        tensors.push((section, (d, vec![0; p.bytes as usize])));
    }

    let per_tensor: Vec<serde_json::Value> = tensors
        .iter()
        .map(|(_, (t, _))| serde_json::json!({"name": t.name, "lossless_from_source": t.flags & 1 == 1, "max_abs_requant_error": null}))
        .collect();
    let prov = serde_json::json!({
        "converter": {"name": "sparkplug-eagle3 fixture", "version": env!("CARGO_PKG_VERSION")},
        "arch": arch.name(), "recipe": "mxfp4", "sources": {"synthetic": {"seed": seed}},
        "per_tensor": per_tensor, "weights_license": "test fixture (synthetic)", "notes": [],
    });
    b.meta(SectionKind::MetaProvenance, serde_json::to_vec(&prov).unwrap()).unwrap();
    for (sec, (t, bytes)) in tensors {
        b.tensor(sec, t, bytes).unwrap();
    }
    b.flags(flags).build().unwrap()
}

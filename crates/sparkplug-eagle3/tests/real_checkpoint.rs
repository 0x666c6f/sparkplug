//! The published drafter, `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` at `5d434e03…`
//! (`eagle3_v7_stock_wild_full3600.safetensors`, 219,652,592 bytes). Ignored by default: they read
//! the 220 MB file, which is not part of the repository. Fetch it with
//!
//! ```text
//! d=~/.cache/sparkplug-eagle3-3tap/5d434e0318b4f472a320b29fa1c497232aeb57e4; mkdir -p $d
//! curl -L -o $d/eagle3_v7_stock_wild_full3600.safetensors \
//!   https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap/resolve/5d434e0318b4f472a320b29fa1c497232aeb57e4/eagle3_v7_stock_wild_full3600.safetensors
//! ```
//!
//! or point `SPARKPLUG_EAGLE3_FILE` at a copy, then run
//! `cargo test --release -p sparkplug-eagle3 --test real_checkpoint -- --ignored --nocapture`.
//! `the_drafter_is_a_fine_tune_of_the_checkpoint_s_mtp_block` also needs `SPARKPLUG_NEMOCHONK_DIR`,
//! the NemoChonk-Nano checkpoint directory (`params.json`, `consolidated-*.safetensors`; read only).
use std::path::PathBuf;

use sparkplug_core::layouts::{int4_decode, mxfp8_decode};
use sparkplug_core::numerics::round_bf16;
use sparkplug_core::weights::{MetaKind, TensorRole, WeightStore};
use sparkplug_core::ArchId;
use sparkplug_eagle3::fixture::{self, V7_STOCK_METADATA};
use sparkplug_eagle3::forward::{BlockWeights, Mat};
use sparkplug_eagle3::inventory::{hf_tensors, hf_tensors_of, DrafterKind, HfOverlay, FC_3TAP, HF_FILES};
use sparkplug_eagle3::splug::{convert_with, Formats};
use sparkplug_eagle3::*;
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::{int4, mxfp8};
use sparkplug_format::MemStore;

fn file() -> PathBuf {
    let p = std::env::var_os("SPARKPLUG_EAGLE3_FILE").map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var_os("HOME").expect("HOME");
        PathBuf::from(home).join(".cache/sparkplug-eagle3-3tap").join(inventory::HF_REVISION).join(HF_FILES[0].name)
    });
    assert!(p.is_file(), "{} is missing: see the module docs to fetch it, or set SPARKPLUG_EAGLE3_FILE", p.display());
    p
}

fn nano() -> Eagle3Arch {
    Eagle3Arch::nemochonk_nano()
}

/// NemoChonk-Nano's drafter interface with a small vocabulary and narrow routed experts: the
/// tensors the file replaces have their real shapes, the frozen ones are synthetic.
fn nano_base_arch() -> Eagle3Arch {
    Eagle3Arch { vocab: 2048, shortlist: 512, expert: sparkplug_core::layouts::ExpertGeom { n_mid: 64, k_lat: 768 }, ..nano() }
}

#[test]
#[ignore = "reads the published 220 MB drafter file"]
fn the_published_file_is_what_the_inventory_says() {
    let p = file();
    let o = HfOverlay::open(&p, &nano()).unwrap();
    assert_eq!(o.kind(), DrafterKind::ThreeTap);
    assert!(o.is_published_layout());
    let sha = o.sha256().unwrap();
    assert_eq!(inventory::known_file(&sha), Some(&HF_FILES[0]), "sha256 {}", sparkplug_format::checksum::hex(&sha));
    assert_eq!(std::fs::metadata(&p).unwrap().len(), HF_FILES[0].bytes);
    let m = o.meta();
    let raw: Vec<(&str, &str)> = m.raw.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(raw, V7_STOCK_METADATA, "the file's __metadata__");
    assert_eq!(
        (m.method.as_str(), m.version.as_str(), m.n_taps, m.use_3tap, m.epoch, m.opt_step),
        ("eagle3_v7_3tap_hass_onpolicy", "v7", 3, Some(true), Some(3), Some(642))
    );
    assert_eq!(m.val_e_l, vec![(3, 2.3272), (4, 2.514), (5, 2.6473)]);
    assert_eq!(m.val_alpha, vec![0.6439, 0.5748, 0.5426, 0.5186, 0.5034]);
    assert_eq!(m.step_weights, vec![1.0, 0.95, 0.9, 0.65, 0.45]);
    // No vocabulary table, head or embedding: 25 tensors, all of the MTP block or the fusion.
    assert_eq!(o.header().entries.len(), 25);
    assert_eq!(
        o.header().entries.iter().map(|e| e.0.clone()).collect::<std::collections::BTreeSet<_>>(),
        hf_tensors(&nano()).into_iter().map(|t| t.name).collect()
    );
    eprintln!("[MEASURED] {}: sha256 {} = the Hub's LFS id at {}", p.display(), sparkplug_format::checksum::hex(&sha), inventory::HF_REVISION);
}

#[test]
#[ignore = "reads the published 220 MB drafter file"]
fn the_real_scales_are_the_reference_exporter_s() {
    let o = HfOverlay::open(&file(), &nano()).unwrap();
    let qs = o.check_qscales().unwrap();
    assert_eq!(qs.len(), 7);
    for q in &qs {
        eprintln!(
            "[MEASURED] {}: {} scales, {} powers of two, {} zero, {} = reference exporter, {} = sparkplug online, exponents [{}, {}], {}/{} weights ({:.3}%) on the E4M3 grid",
            q.name,
            q.scales,
            q.pow2,
            q.zero,
            q.reference,
            q.online,
            q.min_exp,
            q.max_exp,
            q.on_grid,
            q.weights,
            100.0 * q.on_grid as f64 / q.weights as f64
        );
        assert_eq!(q.pow2, q.scales, "{}: every scale is a power of two (what mxfp8::from_checkpoint needs)", q.name);
        assert_eq!(q.zero, 0, "{}", q.name);
        // Measured: each is the reference exporter's scale of its group, and sparkplug's online one.
        assert!(q.exact(), "{q:?}");
        // BF16-trained weights: MXFP8 storage is lossy (a few percent of weights on the grid).
        assert!(q.on_grid < q.weights / 10, "{q:?}");
    }
}

#[test]
#[ignore = "reads the published drafter file and the NemoChonk-Nano checkpoint's headers and MTP tensors"]
fn the_drafter_is_a_fine_tune_of_the_checkpoint_s_mtp_block() {
    let dir = PathBuf::from(std::env::var_os("SPARKPLUG_NEMOCHONK_DIR").expect("SPARKPLUG_NEMOCHONK_DIR: the NemoChonk-Nano checkpoint directory"));
    let params = std::fs::read(dir.join("params.json")).unwrap();
    let e = sparkplug_models::HybridDims::from_params(&params).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&params).unwrap();
    let blocks = sparkplug_format::convert::inventory::parse_pattern(v["hybrid_layer_pattern"].as_str().unwrap()).unwrap().len();
    let a = nano();
    // The architecture the drafter assumes is the checkpoint's.
    assert_eq!(
        (e.d_model as usize, e.vocab as usize, blocks as u16, e.attn_heads as usize, e.head_dim as usize, e.idx_heads as usize, e.idx_dim as usize),
        (a.d_model, a.vocab, a.n_layers, a.heads, a.head_dim, a.idx_heads, a.idx_dim)
    );
    assert_eq!(
        (e.experts as usize, e.top_k as usize, e.expert_hidden as usize, e.expert_latent as usize),
        (a.experts, a.top_k, a.expert.n_mid, a.expert.k_lat)
    );
    assert_eq!((e.eps, e.clamp, e.routed_scale), (a.eps, a.clamp, a.routed_scale));
    // Every tensor but the fusion has the checkpoint's name, dtype and shape.
    let ck = sparkplug_format::convert::safetensors::Checkpoint::open(&dir).unwrap();
    let o = HfOverlay::open(&file(), &a).unwrap();
    assert!(ck.entry(FC_3TAP).is_err(), "the fusion is new");
    for t in hf_tensors_of(&a, DrafterKind::Plain) {
        let c = ck.entry(&t.name).unwrap_or_else(|_| panic!("the checkpoint has no {}", t.name));
        assert_eq!((c.dtype.as_str(), c.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()), (t.dtype.name(), t.shape.clone()), "{}", t.name);
    }
    // How far training moved each tensor from the checkpoint's.
    for t in hf_tensors_of(&a, DrafterKind::Plain) {
        let (x, y) = (ck.read_f32(&t.name).unwrap(), o.read_f32(&t.name).unwrap());
        let dot: f64 = x.iter().zip(&y).map(|(a, b)| *a as f64 * *b as f64).sum();
        let (nx, ny): (f64, f64) = (x.iter().map(|a| (*a as f64).powi(2)).sum(), y.iter().map(|a| (*a as f64).powi(2)).sum());
        let diff: f64 = x.iter().zip(&y).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
        let same = x.iter().zip(&y).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let rel = (diff / nx.max(1e-30)).sqrt();
        let cos = dot / (nx.sqrt() * ny.sqrt()).max(1e-30);
        eprintln!("[MEASURED] {:52} ‖Δ‖/‖ckpt‖ {rel:.4}  cos {cos:.6}  identical {:.2}%", t.name, 100.0 * same as f64 / x.len() as f64);
        // Measured: cos ≥ 0.9955 for every tensor (≥ 0.9988 for the matrices).
        assert!(cos > 0.99, "{}: the drafter's tensor is not a fine-tune of the checkpoint's (cos {cos})", t.name);
    }
}

fn mat_int4(w: &[f32], n: usize, k: usize) -> Mat {
    Mat::Group(int4_decode(&int4::pack(&int4::quantize(w, n, k)), n, k))
}

fn mat_scaled(w: &[f32], s: &[f32], n: usize, k: usize) -> Mat {
    Mat::Group(mxfp8_decode(&mxfp8::pack(&mxfp8::from_checkpoint(w, s, n, k).unwrap()), n, k))
}

fn mat_online(w: &[f32], n: usize, k: usize) -> Mat {
    Mat::Group(mxfp8_decode(&mxfp8::pack(&mxfp8::online(w, n, k)), n, k))
}

fn rows(a: &Eagle3Arch, seed: u64, n: usize) -> Vec<(u32, Vec<f32>, Taps)> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let v = |rng: &mut Rng| (0..a.d_model).map(|_| round_bf16(rng.normal())).collect::<Vec<f32>>();
            let (x0, x1, fin) = (v(&mut rng), v(&mut rng), v(&mut rng));
            ((rng.next_u64() % a.vocab as u64) as u32, fin.clone(), Taps::capture(&x0, &x1, &fin, a.eps))
        })
        .collect()
}

fn run(w: &DrafterWeights, r: &[(u32, Vec<f32>, Taps)], k: usize) -> Vec<BlockOut> {
    let tr: Vec<TrunkRow> = r.iter().map(|(t, fin, taps)| TrunkRow { token: *t, fin, taps: Some(taps) }).collect();
    draft(w, &mut DraftKv::default(), &tr, k)
}

fn bits(o: &[BlockOut]) -> Vec<(u32, Vec<u32>, Vec<u32>)> {
    o.iter().map(|b| (b.token, b.normed.iter().map(|v| v.to_bits()).collect(), b.logits.iter().map(|v| v.to_bits()).collect())).collect()
}

#[test]
#[ignore = "reads the published 220 MB drafter file; builds a 150 MB synthetic base (run with --release)"]
fn the_real_drafter_grafts_and_loads_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = nano_base_arch();
    let base = dir.path().join("nano-synthetic.splug");
    std::fs::write(&base, fixture::partial_base_artifact(&a, ArchId::NEMOCHONK_NANO, 1)).unwrap();
    let out = dir.path().join("nano-synthetic-eagle3.splug");
    let mut o = GraftOptions::new(&base, file(), &out);
    // The base is partial, so `verify` would refuse the graft as well.
    (o.reproducible, o.verify) = (true, false);
    let r = graft(&o).unwrap();
    eprintln!(
        "[MEASURED] graft of the real drafter: convert {:.2} s, write {:.2} s ({} → {} bytes)",
        r.seconds[0], r.seconds[1], r.plan.base_bytes, r.plan.file_bytes
    );
    for t in &r.tensors {
        eprintln!("[MEASURED] {:24} {:12} {:?} lossless {} max |stored − HF| {:e}", t.name, t.format, t.shape, t.lossless, t.max_abs_err);
    }
    assert_eq!(r.plan.drafter.published, Some(&HF_FILES[0]));
    assert_eq!((r.plan.taps, r.plan.fc), (Some([2, 20, 39]), Some(FcFormat::Int4)), "the v7 taps are the default on NemoChonk-Nano");
    a.taps = [2, 20, 39];

    // Production: the HF values through the converter's quantizers, frozen tensors from the base.
    let ov = HfOverlay::open(&file(), &a).unwrap();
    let m = |n: &str| ov.read_f32(n).unwrap();
    let b = |n: &str| m(&format!("mtp_layers.0.{n}"));
    let (d, q, hd, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.expert.k_lat, a.shared_hidden);
    let cat = |names: &[&str]| names.iter().flat_map(|n| b(n)).collect::<Vec<f32>>();
    let w = load(&MemStore::open(&out).unwrap(), &a).unwrap();
    let frozen = load(&MemStore::open(&base).unwrap(), &a).unwrap();
    let mut want = frozen.clone();
    want.fc_3tap = Some(mat_int4(&m(FC_3TAP), d, 3 * d));
    want.block = BlockWeights {
        norm_e: m("mtp_norm_e.weight"),
        norm_h: m("mtp_norm_h.weight"),
        attn_norm: b("attention_norm.weight"),
        ffn_norm: b("ffn_norm.weight"),
        shortcut_norm: b("shortcut_moe_pre_norm.weight"),
        out_norm: m("mtp_norm.weight"),
        eagle: mat_int4(&m("mtp_linear.weight"), d, 2 * d),
        qkv: mat_scaled(
            &cat(&["attention.wq.weight", "attention.wk.weight", "attention.wv.weight"]),
            &cat(&["attention.wq.qscale_weight", "attention.wk.qscale_weight", "attention.wv.qscale_weight"]),
            q + 2 * hd,
            d,
        ),
        indexer: frozen.block.indexer.clone(),
        o_proj: mat_scaled(&b("attention.wo.weight"), &b("attention.wo.qscale_weight"), d, q),
        gate: Mat::dense(a.experts, d, b("gate.weight")),
        router_bias: frozen.block.router_bias.clone(),
        latent_down: mat_online(&b("routed_expert_down_proj.weight"), lat, d),
        latent_norm: b("routed_expert_norm.weight"),
        latent_up: mat_online(&b("routed_expert_up_proj.weight"), d, lat),
        experts: frozen.block.experts.clone(),
        shared_w1: mat_int4(&b("shared_experts.w1.weight"), sh, d),
        shared_w2: mat_int4(&b("shared_experts.w2.weight"), d, sh),
    };
    assert!(w == want, "the grafted drafter is the HF values through the converter's quantizers");
    let tr = rows(&a, 2, 2);
    let (pw, pr) = (run(&w, &tr, 3), run(&want, &tr, 3));
    assert_eq!(bits(&pw), bits(&pr), "drafts agree to the bit");

    // BF16: the HF values exactly, in an artifact with the same frozen tensors.
    let bf = convert_with(&a, Formats::new(Precision::Bf16), &ov).unwrap();
    assert!(bf.iter().all(|c| c.desc.flags & 1 == 1), "BF16 stores the file's values");
    let mut exact = want.clone();
    exact.fc_3tap = Some(Mat::dense(d, 3 * d, m(FC_3TAP)));
    exact.block.eagle = Mat::dense(d, 2 * d, m("mtp_linear.weight"));
    exact.block.qkv = Mat::dense(q + 2 * hd, d, cat(&["attention.wq.weight", "attention.wk.weight", "attention.wv.weight"]));
    exact.block.o_proj = Mat::dense(d, q, b("attention.wo.weight"));
    exact.block.latent_down = Mat::dense(lat, d, b("routed_expert_down_proj.weight"));
    exact.block.latent_up = Mat::dense(d, lat, b("routed_expert_up_proj.weight"));
    exact.block.shared_w1 = Mat::dense(sh, d, b("shared_experts.w1.weight"));
    exact.block.shared_w2 = Mat::dense(d, sh, b("shared_experts.w2.weight"));
    let by = |n: &str| bf.iter().find(|c| c.desc.name == n).unwrap();
    let dense = |n: &str, rows: usize, k: usize| Mat::dense(rows, k, sparkplug_core::numerics::bf16_slice_to_f32(&by(n).bytes));
    assert_eq!(dense("mtp.eagle3.fc_3tap", d, 3 * d), exact.fc_3tap.clone().unwrap());
    assert_eq!(dense("mtp.eagle", d, 2 * d), exact.block.eagle);
    assert_eq!(dense("mtp.dsa.qkv_proj", q + 2 * hd, d), exact.block.qkv);
    assert_eq!(dense("mtp.moe.shared.w1", sh, d), exact.block.shared_w1);
    let pe = run(&exact, &tr, 3);
    // The production formats against the trained BF16 values, on synthetic rows through a
    // synthetic head and experts: the block's sensitivity to its own quantization, not acceptance.
    let cos = |x: &[f32], y: &[f32]| {
        let dot: f64 = x.iter().zip(y).map(|(a, b)| *a as f64 * *b as f64).sum();
        dot / (x.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt() * y.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt())
    };
    for (i, (x, y)) in pw.iter().zip(&pe).enumerate() {
        let dmax = x.logits.iter().zip(&y.logits).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let scale = y.logits.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "[MEASURED, synthetic rows] draft {i}: cos(normed output) {:.6}; token {} vs BF16 {}; max |Δlogit| {dmax:.4} (max |logit| {scale:.3})",
            cos(&x.normed, &y.normed),
            x.token,
            y.token
        );
    }
    assert!(cos(&pw[0].normed, &pe[0].normed) > 0.9, "quantization does not change what the first draft computes");
    // The tap list and the fusion's format are in the artifact.
    let s = MemStore::open(&out).unwrap();
    assert_eq!(splug::taps(&s, &a).unwrap(), Some([2, 20, 39]));
    assert_eq!(s.tensor(TensorRole::MtpFc3Tap, Some(40)).unwrap().desc.format(), Some(sparkplug_core::weights::TensorFormat::Int4G32T16));
    let prov: serde_json::Value = serde_json::from_slice(s.metadata(MetaKind::Provenance).unwrap()).unwrap();
    assert_eq!(prov["eagle3"]["drafter"]["published"]["revision"], inventory::HF_REVISION);
}

//! The graft end to end on synthetic inputs: a base `.splug` and a drafter file under the HF names
//! → an artifact that `verify` accepts, whose drafter `splug::load` reads as the HF values through
//! the converter's quantizers, and whose every other byte is the base's. On the tiny fixture: a
//! plain graft is the conversion of the patched checkpoint, and the engine runs it.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use sparkplug_core::layouts::{int4_decode, mxfp8_decode};
use sparkplug_core::weights::{MetaKind, TensorRole, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_eagle3::fixture::{self, V7_STOCK_METADATA};
use sparkplug_eagle3::forward::{BlockWeights, Mat};
use sparkplug_eagle3::graft::{arch_of, dry_run, GraftPlan};
use sparkplug_eagle3::inventory::{DrafterKind, FC_3TAP};
use sparkplug_eagle3::*;
use sparkplug_format::convert::safetensors::encode;
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::{int4, mxfp8};
use sparkplug_format::reader::Artifact;
use sparkplug_format::MemStore;

fn a() -> Eagle3Arch {
    fixture::tiny()
}

struct Files {
    dir: tempfile::TempDir,
}

impl Files {
    fn new() -> Files {
        Files { dir: tempfile::tempdir().unwrap() }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }
    fn base(&self, a: &Eagle3Arch, arch: ArchId, seed: u64) -> PathBuf {
        let p = self.path(&format!("base-{seed}.splug"));
        std::fs::write(&p, fixture::base_artifact(a, arch, seed)).unwrap();
        p
    }
    fn drafter(&self, a: &Eagle3Arch, kind: DrafterKind, v: &HashMap<String, Vec<f32>>, name: &str) -> PathBuf {
        let p = self.path(name);
        let meta: &[(&str, &str)] = if kind == DrafterKind::ThreeTap { &V7_STOCK_METADATA } else { &[] };
        std::fs::write(&p, fixture::safetensors(a, kind, v, meta)).unwrap();
        p
    }
}

fn opts(base: &Path, drafter: &Path, out: &Path) -> GraftOptions {
    let mut o = GraftOptions::new(base, drafter, out);
    o.reproducible = true;
    o.taps = Some([1, 3, 5]);
    o.threads = Some(2);
    o
}

fn store(p: &Path) -> MemStore {
    MemStore::open(p).unwrap()
}

fn hf_shape(a: &Eagle3Arch, name: &str) -> Vec<usize> {
    sparkplug_eagle3::inventory::hf_tensors(a).into_iter().find(|t| t.name == name).unwrap().shape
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

/// The drafter's block straight from the HF values through the converter's quantizers, without
/// the overlay code: what a conversion of a checkpoint holding these MTP tensors would store.
fn block_from_hf(m: &HashMap<String, Vec<f32>>, a: &Eagle3Arch, frozen: &BlockWeights) -> BlockWeights {
    let (d, q, hd, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.expert.k_lat, a.shared_hidden);
    let b = |n: &str| m[&format!("mtp_layers.0.{n}")].clone();
    let cat = |names: &[&str]| names.iter().flat_map(|n| b(n)).collect::<Vec<f32>>();
    BlockWeights {
        norm_e: m["mtp_norm_e.weight"].clone(),
        norm_h: m["mtp_norm_h.weight"].clone(),
        attn_norm: b("attention_norm.weight"),
        ffn_norm: b("ffn_norm.weight"),
        shortcut_norm: b("shortcut_moe_pre_norm.weight"),
        out_norm: m["mtp_norm.weight"].clone(),
        eagle: mat_int4(&m["mtp_linear.weight"], d, 2 * d),
        qkv: mat_scaled(
            &cat(&["attention.wq.weight", "attention.wk.weight", "attention.wv.weight"]),
            &cat(&["attention.wq.qscale_weight", "attention.wk.qscale_weight", "attention.wv.qscale_weight"]),
            q + 2 * hd,
            d,
        ),
        indexer: frozen.indexer.clone(),
        o_proj: mat_scaled(&b("attention.wo.weight"), &b("attention.wo.qscale_weight"), d, q),
        gate: Mat::dense(a.experts, d, b("gate.weight")),
        router_bias: frozen.router_bias.clone(),
        latent_down: mat_online(&b("routed_expert_down_proj.weight"), lat, d),
        latent_norm: b("routed_expert_norm.weight"),
        latent_up: mat_online(&b("routed_expert_up_proj.weight"), d, lat),
        experts: frozen.experts.clone(),
        shared_w1: mat_int4(&b("shared_experts.w1.weight"), sh, d),
        shared_w2: mat_int4(&b("shared_experts.w2.weight"), d, sh),
    }
}

fn trunk(a: &Eagle3Arch, seed: u64, rows: usize) -> Vec<(u32, Vec<f32>, Taps)> {
    let mut rng = Rng::new(seed);
    (0..rows)
        .map(|_| {
            let v = |rng: &mut Rng| (0..a.d_model).map(|_| sparkplug_core::numerics::round_bf16(rng.normal())).collect::<Vec<f32>>();
            let (x0, x1, fin) = (v(&mut rng), v(&mut rng), v(&mut rng));
            ((rng.next_u64() % a.vocab as u64) as u32, fin.clone(), Taps::capture(&x0, &x1, &fin, a.eps))
        })
        .collect()
}

fn drafts(w: &DrafterWeights, rows: &[(u32, Vec<f32>, Taps)], k: usize) -> Vec<(u32, Vec<u32>)> {
    let tr: Vec<TrunkRow> = rows.iter().map(|(t, fin, taps)| TrunkRow { token: *t, fin, taps: Some(taps) }).collect();
    draft(w, &mut DraftKv::default(), &tr, k).iter().map(|o| (o.token, o.logits.iter().map(|x| x.to_bits()).collect())).collect()
}

/// Every tensor outside the MTP section, and every MTP tensor the graft keeps, has the base's
/// descriptor (but the offset) and bytes; every copied section keeps its digest.
fn assert_untouched(base: &MemStore, out: &MemStore, mtp_kept: &[String]) {
    let (ab, ao) = (base.artifact(), out.artifact());
    let mtp_of = |art: &Artifact| art.sections.iter().position(|s| s.kind() == Some(sparkplug_format::tables::SectionKind::Mtp)).unwrap();
    for t in &ab.tensors {
        let in_mtp = t.section_index as usize == mtp_of(ab);
        if in_mtp && !mtp_kept.contains(&t.name) {
            continue;
        }
        let o = ao.by_name(&t.name).unwrap_or_else(|| panic!("{} missing", t.name));
        assert_eq!(
            (o.role, o.layer, o.format, o.shape, o.bytes, o.stride_bytes, o.crc32c, o.flags),
            (t.role, t.layer, t.format, t.shape, t.bytes, t.stride_bytes, t.crc32c, t.flags)
        );
        let bytes = |s: &MemStore, d: &sparkplug_core::weights::TensorDesc| s.bytes()[d.offset as usize..(d.offset + d.bytes) as usize].to_vec();
        assert_eq!(bytes(out, o), bytes(base, t), "{}", t.name);
    }
    let payload = |art: &Artifact| -> Vec<(u32, u32, [u8; 32])> {
        art.sections
            .iter()
            .filter(|s| s.kind().is_some_and(|k| !k.is_meta() && k != sparkplug_format::tables::SectionKind::Mtp))
            .map(|s| (s.kind, s.index, s.blake3))
            .collect()
    };
    assert_eq!(payload(ao), payload(ab));
}

#[test]
fn a_3tap_graft_is_the_drafter_through_the_converter_s_quantizers() {
    let f = Files::new();
    let mut a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 1);
    let m = fixture::drafter(&a, DrafterKind::ThreeTap, 2);
    let file = f.drafter(&a, DrafterKind::ThreeTap, &m, "eagle3.safetensors");
    let out = f.path("grafted.splug");
    let r = graft(&opts(&base, &file, &out)).unwrap();
    assert_eq!((r.plan.replaced.len(), r.plan.added.clone(), r.plan.removed.len()), (10, vec!["mtp.eagle3.fc_3tap".to_string(), "mtp.eagle3.taps".into()], 0));
    assert_eq!(
        r.plan.kept,
        [
            "mtp.dsa.indexer.wq_b",
            "mtp.dsa.indexer.wk_wp",
            "mtp.dsa.indexer.norms",
            "mtp.moe.router_biases",
            "mtp.draft_head",
            "mtp.shortlist_ids",
            "mtp.moe.experts"
        ]
    );
    assert_eq!(r.plan.dropped, ["mtp_layers.0.shared_experts.w1.qscale_weight", "mtp_layers.0.shared_experts.w2.qscale_weight", "mtp_linear.qscale_weight"]);
    assert_eq!(std::fs::metadata(&out).unwrap().len(), r.plan.file_bytes);
    assert!(r.verify.is_some());
    // The file's identity and training record are what the provenance says.
    let of_file = std::fs::read(&file).unwrap();
    assert_eq!((r.plan.drafter.bytes, r.plan.drafter.sha256), (of_file.len() as u64, sparkplug_eagle3::sha256::sha256(&of_file)));
    assert!(r.plan.drafter.published.is_none() && r.plan.drafter.published_layout);
    assert_eq!(r.plan.drafter.meta.method, "eagle3_v7_3tap_hass_onpolicy");
    assert!(r.plan.qscales.iter().all(|q| q.exact()), "{:?}", r.plan.qscales);

    let (sb, so) = (store(&base), store(&out));
    assert_untouched(&sb, &so, &r.plan.kept);
    a.taps = [1, 3, 5];
    let w = load(&so, &a).unwrap();
    let frozen = load(&sb, &a).unwrap();
    assert!(frozen.fc_3tap.is_none(), "the base is a plain drafter");
    let mut want = frozen.clone();
    want.block = block_from_hf(&m, &a, &frozen.block);
    want.fc_3tap = Some(mat_int4(&m[FC_3TAP], a.d_model, 3 * a.d_model));
    assert_eq!(w.block, want.block);
    assert_eq!(w, want);
    let rows = trunk(&a, 3, 3);
    assert_eq!(drafts(&w, &rows, 3), drafts(&want, &rows, 3));
    assert_ne!(drafts(&w, &rows, 3), drafts(&frozen, &rows, 3), "the drafter changed");

    // The provenance names the file and keeps the base's record.
    let prov: serde_json::Value = serde_json::from_slice(so.metadata(MetaKind::Provenance).unwrap()).unwrap();
    let e = &prov["eagle3"];
    assert_eq!(e["drafter"]["sha256"], sparkplug_format::checksum::hex(&r.plan.drafter.sha256));
    assert_eq!(e["drafter"]["training_metadata"]["opt_step"], "642");
    assert_eq!(e["taps"], serde_json::json!([1, 3, 5]));
    assert_eq!(e["fc_3tap_format"], "int4");
    assert_eq!(prov["sources"]["synthetic"]["seed"], 1);
    let per: Vec<&serde_json::Value> = prov["per_tensor"].as_array().unwrap().iter().filter(|x| x["source"] == "eagle3").collect();
    assert_eq!(per.len(), 12);
    // The loader refuses the artifact for a trunk that captures other layers.
    let mut other = a.clone();
    other.taps = [0, 3, 5];
    assert!(matches!(load(&so, &other), Err(splug::DrafterError::Taps(_))));
}

#[test]
fn fc_3tap_can_be_stored_in_bf16_or_mxfp8() {
    let f = Files::new();
    let mut a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 4);
    let m = fixture::drafter(&a, DrafterKind::ThreeTap, 5);
    let file = f.drafter(&a, DrafterKind::ThreeTap, &m, "eagle3.safetensors");
    a.taps = [1, 3, 5];
    let d = a.d_model;
    for (fc, want) in [(FcFormat::Bf16, Mat::dense(d, 3 * d, m[FC_3TAP].clone())), (FcFormat::Mxfp8, mat_online(&m[FC_3TAP], d, 3 * d))] {
        let out = f.path(&format!("{}.splug", fc.name()));
        let mut o = opts(&base, &file, &out);
        o.fc = Some(fc);
        let r = graft(&o).unwrap();
        assert_eq!(r.plan.fc, Some(fc));
        let w = load(&store(&out), &a).unwrap();
        assert_eq!(w.fc_3tap, Some(want), "{fc:?}");
        let t = r.tensors.iter().find(|t| t.name == "mtp.eagle3.fc_3tap").unwrap();
        assert_eq!(t.lossless, fc == FcFormat::Bf16);
    }
}

#[test]
fn a_plain_drafter_over_a_graft_removes_the_fusion_and_matches_a_plain_graft() {
    let f = Files::new();
    let a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 6);
    let three = f.drafter(&a, DrafterKind::ThreeTap, &fixture::drafter(&a, DrafterKind::ThreeTap, 7), "three.safetensors");
    let pm = fixture::drafter(&a, DrafterKind::Plain, 8);
    let plain = f.drafter(&a, DrafterKind::Plain, &pm, "plain.safetensors");
    let g1 = f.path("g1.splug");
    graft(&opts(&base, &three, &g1)).unwrap();
    let g2 = f.path("g2.splug");
    let mut o = opts(&g1, &plain, &g2);
    o.taps = None;
    let r2 = graft(&o).unwrap();
    assert_eq!(r2.plan.removed, ["mtp.eagle3.fc_3tap", "mtp.eagle3.taps"]);
    assert!(r2.plan.added.is_empty() && r2.plan.taps.is_none());
    let direct = f.path("direct.splug");
    let r3 = graft(&GraftOptions { taps: None, ..opts(&base, &plain, &direct) }).unwrap();
    // The same payload, digest for digest: grafting is a function of base payload and drafter.
    assert_eq!(r2.payload_blake3, r3.payload_blake3);
    let s2 = store(&g2);
    assert!(s2.tensor(TensorRole::MtpFc3Tap, Some(a.mtp_layer())).is_err() && s2.tensor(TensorRole::MtpTaps, Some(a.mtp_layer())).is_err());
    let w = load(&s2, &a).unwrap();
    assert!(w.fc_3tap.is_none());
    assert_eq!(w.block, block_from_hf(&pm, &a, &load(&store(&base), &a).unwrap().block));
    // Taps or an fc_3tap format for a plain drafter are usage errors.
    assert!(matches!(graft(&opts(&base, &plain, &f.path("x.splug"))), Err(GraftError::Usage(m)) if m.contains("--eagle3-taps")));
    let fc = GraftOptions { taps: None, fc: Some(FcFormat::Bf16), ..opts(&base, &plain, &f.path("x.splug")) };
    assert!(matches!(graft(&fc), Err(GraftError::Usage(m)) if m.contains("--eagle3-fc")));
    assert!(!f.path("x.splug").exists());
}

#[test]
fn a_reproducible_graft_is_byte_for_byte_deterministic_and_the_dry_run_predicts_it() {
    let f = Files::new();
    let a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 9);
    let file = f.drafter(&a, DrafterKind::ThreeTap, &fixture::drafter(&a, DrafterKind::ThreeTap, 10), "eagle3.safetensors");
    let (x, y, z) = (f.path("x.splug"), f.path("y.splug"), f.path("z.splug"));
    let plan: GraftPlan = dry_run(&opts(&base, &file, &x)).unwrap();
    assert!(!x.exists(), "a dry run writes nothing");
    let rx = graft(&opts(&base, &file, &x)).unwrap();
    graft(&opts(&base, &file, &y)).unwrap();
    assert_eq!(std::fs::read(&x).unwrap(), std::fs::read(&y).unwrap());
    assert_eq!(plan.file_bytes, std::fs::metadata(&x).unwrap().len());
    assert_eq!(
        (plan.tensors, plan.sections, plan.mtp_bytes, &plan.replaced, &plan.added),
        (rx.plan.tensors, rx.plan.sections, rx.plan.mtp_bytes, &rx.plan.replaced, &rx.plan.added)
    );
    // Without --reproducible: the same payload, another uuid and a creation time.
    let rz = graft(&GraftOptions { reproducible: false, ..opts(&base, &file, &z) }).unwrap();
    assert_eq!(rz.payload_blake3, rx.payload_blake3);
    let (hx, hz) = (Artifact::open(&x).unwrap().0.header, Artifact::open(&z).unwrap().0.header);
    assert_ne!(hx.uuid, hz.uuid);
    assert!(hz.created_unix_s > 0 && hx.created_unix_s == 0);
    // An existing output needs --force; the base itself is never the output.
    assert!(matches!(graft(&opts(&base, &file, &x)), Err(GraftError::Io(m)) if m.contains("--force")));
    assert!(graft(&GraftOptions { force: true, ..opts(&base, &file, &x) }).is_ok());
    assert!(matches!(graft(&GraftOptions { force: true, ..opts(&base, &file, &base) }), Err(GraftError::Usage(_))));
}

#[test]
fn drafters_that_do_not_fit_are_refused_and_nothing_is_left_behind() {
    let f = Files::new();
    let a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 11);
    let m = fixture::drafter(&a, DrafterKind::ThreeTap, 12);
    let out = f.path("out.splug");
    let run = |file: &Path, o: Option<GraftOptions>| graft(&o.unwrap_or_else(|| opts(&base, file, &out)));
    // A drafter for another width.
    let small = Eagle3Arch { d_model: 32, ..a.clone() };
    let other = f.drafter(&small, DrafterKind::ThreeTap, &fixture::drafter(&small, DrafterKind::ThreeTap, 1), "small.safetensors");
    assert!(matches!(run(&other, None), Err(GraftError::Mismatch(m)) if m.contains("expected")), "width");
    // A reduced draft vocabulary.
    let mut bytes = fixture::safetensors(&a, DrafterKind::ThreeTap, &m, &[]);
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut h: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let end = sparkplug_eagle3::inventory::payload_bytes(&a);
    h["d2t"] = serde_json::json!({"dtype": "I64", "shape": [256], "data_offsets": [end, end + 2048]});
    let mut hj = serde_json::to_vec(&h).unwrap();
    while hj.len() % 8 != 0 {
        hj.push(b' ');
    }
    let payload = bytes.split_off(8 + n);
    let mut d2t = (hj.len() as u64).to_le_bytes().to_vec();
    d2t.extend(hj);
    d2t.extend(payload);
    d2t.extend(vec![0u8; 2048]);
    let p = f.path("d2t.safetensors");
    std::fs::write(&p, d2t).unwrap();
    assert!(matches!(run(&p, None), Err(GraftError::Mismatch(m)) if m.contains("d2t")), "d2t");
    // A scale that is not a power of two.
    let mut bad = m.clone();
    bad.get_mut("mtp_linear.qscale_weight").unwrap()[3] = 0.3;
    let p = f.drafter(&a, DrafterKind::ThreeTap, &bad, "bad.safetensors");
    assert!(matches!(run(&p, None), Err(GraftError::Mismatch(m)) if m.contains("power of two")), "scale");
    // Taps: none for a base without a default, or taps the fusion cannot read.
    let good = f.drafter(&a, DrafterKind::ThreeTap, &m, "good.safetensors");
    assert!(matches!(run(&good, Some(GraftOptions { taps: None, ..opts(&base, &good, &out) })), Err(GraftError::Usage(m)) if m.contains("--eagle3-taps")));
    assert!(matches!(run(&good, Some(GraftOptions { taps: Some([3, 1, 5]), ..opts(&base, &good, &out) })), Err(GraftError::Usage(_))));
    // A damaged base: the copy checks every digest, and leaves no temporary file.
    let mut b = std::fs::read(&base).unwrap();
    let art = Artifact::open(&base).unwrap().0;
    let e = art.by_name("embed.tok").unwrap();
    b[e.offset as usize + 5] ^= 0x40;
    let damaged = f.path("damaged.splug");
    std::fs::write(&damaged, b).unwrap();
    assert!(matches!(run(&good, Some(opts(&damaged, &good, &out))), Err(GraftError::Base(_))));
    let left: Vec<_> =
        std::fs::read_dir(f.dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.starts_with("out.splug")).collect();
    assert!(left.is_empty(), "{left:?}");
    // A base without an MTP block.
    let mut ib = sparkplug_format::image::ImageBuilder::new(ArchId::TINY_FIXTURE, RecipeId::MXFP4);
    ib.meta(sparkplug_format::tables::SectionKind::MetaParams, fixture::params_json(&a, ArchId::TINY_FIXTURE, None).into_bytes()).unwrap();
    let s = ib.section(sparkplug_format::tables::SectionKind::Trunk, 0, 1).unwrap();
    let norm = sparkplug_core::numerics::f32_to_bf16_bytes(&vec![1.0; a.d_model]);
    ib.tensor(s, sparkplug_format::image::desc("blk.0.mixer_norm", TensorRole::ResidMixerNorm as u16, 0, 1, &[a.d_model as u32], norm.len() as u64), norm)
        .unwrap();
    let nomtp = f.path("nomtp.splug");
    std::fs::write(&nomtp, ib.build().unwrap()).unwrap();
    assert!(matches!(run(&good, Some(opts(&nomtp, &good, &out))), Err(GraftError::Mismatch(m)) if m.contains("no MTP")));
    assert!(!out.exists());
}

/// Scales that are not those of the weights halve them or worse, and a NaN is an ordinary number once
/// it is an INT4 code. Neither is grafted, nor does a dry run have it that they would be.
#[test]
fn stale_scales_and_weights_that_are_not_finite_are_refused() {
    let f = Files::new();
    let a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 21);
    let out = f.path("out.splug");
    for kind in [DrafterKind::Plain, DrafterKind::ThreeTap] {
        let m = fixture::drafter(&a, kind, 22);
        let of = |m: &HashMap<String, Vec<f32>>| {
            let taps = (kind == DrafterKind::ThreeTap).then_some([1, 3, 5]);
            GraftOptions { taps, ..opts(&base, &f.drafter(&a, kind, m, "d.safetensors"), &out) }
        };
        let run = |m: &HashMap<String, Vec<f32>>| graft(&of(m));
        let refusal = |m: &HashMap<String, Vec<f32>>| match run(m) {
            Err(GraftError::Mismatch(why)) => {
                assert_eq!(dry_run(&of(m)).map(|plan| plan.file_bytes), Err(GraftError::Mismatch(why.clone())), "{kind:?}: a dry run");
                why
            }
            other => panic!("{kind:?}: {:?}", other.map(|r| r.plan.file_bytes)),
        };
        let mut stale = m.clone();
        stale.iter_mut().filter(|(n, _)| n.ends_with(".qscale_weight")).for_each(|(_, s)| s.iter_mut().for_each(|x| *x /= 64.0));
        let why = refusal(&stale);
        assert!(why.contains("does not fit its weights"), "{why}");
        for name in m.keys().filter(|name| name.ends_with(".qscale_weight")) {
            let mut bad = m.clone();
            bad.get_mut(name).unwrap()[3] = 0.3;
            let why = refusal(&bad);
            assert!(why.contains("power of two"), "{name}: {why}");
        }
        for name in m.keys() {
            let mut bad = m.clone();
            *bad.get_mut(name).unwrap().last_mut().unwrap() = f32::NAN;
            let why = refusal(&bad);
            assert!(why.contains(name.as_str()) && why.contains("non-finite"), "{name}: {why}");
        }
        assert!(!out.exists());
        run(&m).unwrap();
        std::fs::remove_file(&out).unwrap();
    }
}

/// The exporter gives a group of zeros the scale 0. Such a drafter is grafted, and its zeros stay zeros.
#[test]
fn a_drafter_with_a_dead_row_is_grafted() {
    let f = Files::new();
    let a = a();
    let base = f.base(&a, ArchId::TINY_FIXTURE, 23);
    let mut m = fixture::drafter(&a, DrafterKind::ThreeTap, 24);
    // A row of each matrix that has scales.
    for name in m.keys().filter(|name| name.ends_with(".qscale_weight")).cloned().collect::<Vec<_>>() {
        let weight = name.replace(".qscale_weight", ".weight");
        let k = hf_shape(&a, &weight)[1];
        m.get_mut(&weight).unwrap()[3 * k..4 * k].fill(0.0);
        m.get_mut(&name).unwrap()[3 * k / 32..4 * k / 32].fill(0.0);
    }
    let out = f.path("out.splug");
    let o = opts(&base, &f.drafter(&a, DrafterKind::ThreeTap, &m, "d.safetensors"), &out);
    let plan = dry_run(&o).unwrap();
    assert!(plan.qscales.iter().all(|q| q.zero > 0 && q.reference == q.scales), "{:?}", plan.qscales);
    graft(&o).unwrap();
    let w = load(&store(&out), &Eagle3Arch { taps: [1, 3, 5], ..a.clone() }).unwrap();
    let x = vec![1.0; a.dsa_q().max(2 * a.d_model)];
    for (name, mat) in
        [("qkv", &w.block.qkv), ("o_proj", &w.block.o_proj), ("eagle", &w.block.eagle), ("shared.w1", &w.block.shared_w1), ("shared.w2", &w.block.shared_w2)]
    {
        let y = mat.matvec(&x[..mat.k()]);
        assert_eq!(y[3], 0.0, "{name}");
        assert!(y[..3].iter().all(|y| *y != 0.0), "{name}: {:?}", &y[..4]);
    }
}

/// A reader ignores a section of a kind that it does not know, so a graft that loses one passes for a good one.
#[test]
fn a_base_that_cannot_be_carried_over_as_it_is_is_refused() {
    use sparkplug_core::weights::TensorFormat;
    use sparkplug_format::fixture::Unsealed;
    use sparkplug_format::image::{desc, ImageBuilder};
    use sparkplug_format::tables::{SectionEntry, SectionKind};
    let f = Files::new();
    let a = a();
    let out = f.path("out.splug");
    let plain = f.drafter(&a, DrafterKind::Plain, &fixture::drafter(&a, DrafterKind::Plain, 42), "plain.safetensors");
    let three = f.drafter(&a, DrafterKind::ThreeTap, &fixture::drafter(&a, DrafterKind::ThreeTap, 43), "three.safetensors");
    let refused = |base: &Unsealed, says: &str| {
        let odd = f.path("odd.splug");
        std::fs::write(&odd, base.clone().seal()).unwrap();
        assert!(Artifact::open(&odd).is_ok(), "{says}: an artifact all the same");
        for o in [GraftOptions { taps: None, ..opts(&odd, &plain, &out) }, opts(&odd, &three, &out)] {
            let want = GraftError::Base(sparkplug_format::FormatError::Unsupported(says.into()));
            assert_eq!((dry_run(&o).map(|_| ()), graft(&o).map(|_| ())), (Err(want.clone()), Err(want)));
        }
        assert!(!out.exists());
    };
    // A base that is a graft itself, whose tables have room for one more section.
    let base = f.path("base.splug");
    graft(&GraftOptions { taps: None, ..opts(&f.base(&a, ArchId::TINY_FIXTURE, 41), &plain, &base) }).unwrap();
    let base = Unsealed::read(&base).unwrap();
    let end = |s: &SectionEntry| s.offset + s.bytes;
    let blobs = base.sections.iter().filter(|s| s.kind().unwrap().is_meta()).map(end).max().unwrap();
    let mtp = base.sections.iter().find(|s| s.kind() == Some(SectionKind::Mtp)).unwrap();
    // Between the metadata and the payload, right behind the MTP block, and nowhere.
    for (offset, bytes) in [(blobs + 1, 5000), (end(mtp), 5000), (mtp.offset, 0)] {
        let mut later = base.clone();
        later.bytes[offset as usize..][..bytes].fill(7);
        later.sections.push(SectionEntry { kind: 99, index: 0, offset, bytes: bytes as u64, crc32c: 0, flags: 0, blake3: [0; 32] });
        refused(&later, "section 14 is of kind 99, which this version does not know and cannot carry over");
    }
    // Tensors on half pages are less than a reader takes (WEIGHT_FORMAT.md §2). Such a file is no artifact any more, and
    // so it is no base: the reader's refusal is the graft's.
    let mut finer = base;
    finer.header.align_tensor = 2048;
    let odd = f.path("finer.splug");
    std::fs::write(&odd, finer.seal()).unwrap();
    let no_artifact = sparkplug_format::FormatError::Invalid("align_tensor is 2048, not a power of two from 4096 up".into());
    assert_eq!(Artifact::open(&odd).map(|_| ()), Err(no_artifact.clone()));
    for o in [GraftOptions { taps: None, ..opts(&odd, &plain, &out) }, opts(&odd, &three, &out)] {
        let want = GraftError::Base(no_artifact.clone());
        assert_eq!((dry_run(&o).map(|_| ()), graft(&o).map(|_| ())), (Err(want.clone()), Err(want)));
    }
    assert!(!out.exists());
    // More than this version's is a writer's to promise, and a reader takes the file if it keeps the promise. The
    // fixture's does not, with its tensors on every page: here is one whose only tensor, and whose footer, are on
    // pages of twice the size. The graft would lay out the index of the result for the pages of this version.
    let coarser = f.path("coarser.splug");
    let mut image = ImageBuilder::new(ArchId::TINY_FIXTURE, RecipeId::MXFP4);
    let trunk = image.section(SectionKind::Trunk, 0, 0).unwrap();
    image.tensor(trunk, desc("blk.0.mixer_norm", TensorRole::ResidMixerNorm as u16, 0, TensorFormat::RawBf16 as u16, &[4096], 8192), vec![0; 8192]).unwrap();
    std::fs::write(&coarser, image.build().unwrap()).unwrap();
    let mut coarser = Unsealed::read(&coarser).unwrap();
    coarser.header.align_tensor = 8192;
    refused(&coarser, "tiles, tensors and sections are aligned to [128, 8192, 2097152] bytes, and not to [128, 4096, 2097152]");
}

/// The output keeps what it held until the graft has verified: here the base lacks a tensor, which
/// the copy does not notice.
#[test]
fn a_graft_that_does_not_verify_replaces_nothing() {
    let f = Files::new();
    let a = a();
    let mut base = sparkplug_format::fixture::Unsealed::read(&f.base(&a, ArchId::TINY_FIXTURE, 31)).unwrap();
    base.remove("blk.0.mixer_logits");
    let (partial, out) = (f.path("partial.splug"), f.path("out.splug"));
    std::fs::write(&partial, base.seal()).unwrap();
    std::fs::write(&out, b"the artifact in use").unwrap();
    let drafter = f.drafter(&a, DrafterKind::ThreeTap, &fixture::drafter(&a, DrafterKind::ThreeTap, 32), "d.safetensors");
    let o = GraftOptions { force: true, ..opts(&partial, &drafter, &out) };
    assert!(matches!(graft(&o), Err(GraftError::Verify(m)) if m.contains("blk.0.mixer_logits")));
    // Nor does one that was not verified.
    assert!(matches!(graft(&GraftOptions { verify: false, ..o }), Err(GraftError::Io(m)) if m.contains("--no-verify")));
    assert_eq!(std::fs::read(&out).unwrap(), b"the artifact in use");
    let left: Vec<_> =
        std::fs::read_dir(f.dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.contains(".tmp.")).collect();
    assert!(left.is_empty(), "{left:?}");
}

/// The tiny fixture's artifact as the converter writes it, and its checkpoint.
fn tiny_fixture(dir: &Path, recipe: RecipeId) -> (sparkplug_format::fixture::TinyPaths, PathBuf) {
    let (paths, r) = sparkplug_format::fixture::build_artifact(dir, 7, recipe).unwrap();
    (paths, r.output)
}

#[test]
fn the_base_s_architecture_is_what_the_engine_reads() {
    let dir = tempfile::tempdir().unwrap();
    let (_, splug) = tiny_fixture(dir.path(), RecipeId::MXFP4);
    let s = store(&splug);
    let a = arch_of(s.artifact(), s.metadata(MetaKind::Params).unwrap()).unwrap();
    let e = sparkplug_models::HybridDims::from_params(s.metadata(MetaKind::Params).unwrap()).unwrap();
    use sparkplug_format::fixture as fx;
    assert_eq!((a.d_model, a.vocab, a.n_layers, a.heads, a.head_dim), (fx::D, fx::VOCAB, 2, fx::HEADS, fx::HEAD_DIM));
    assert_eq!(
        (a.experts, a.top_k, a.expert.n_mid, a.expert.k_lat, a.shared_hidden, a.shortlist),
        (fx::EXPERTS, fx::TOP_K, fx::EXPERT_HIDDEN, fx::EXPERT_LATENT, fx::EXPERT_HIDDEN, fx::SHORTLIST)
    );
    assert_eq!((a.eps, a.clamp, a.routed_scale, a.top_k as u32, a.experts as u32), (e.eps, e.clamp, e.routed_scale, e.top_k, e.experts));
    assert_eq!(a.taps, [0; 3], "no default taps off NemoChonk-Nano");
    assert_eq!(sparkplug_eagle3::graft::default_taps(ArchId::NEMOCHONK_NANO, 40), Some([2, 20, 39]));
}

/// What a base says of itself is read before anything is checked against it, so any of it can be wrong.
#[test]
fn a_base_whose_dimensions_are_none_is_refused() {
    use sparkplug_format::fixture::parts::Parts;
    use sparkplug_format::tables::SectionKind;
    let whole = Parts::of(&fixture::base_artifact(&a(), ArchId::TINY_FIXTURE, 51)).unwrap();
    let read = |p: &Parts| {
        let s = MemStore::from_bytes(&p.seal().unwrap()).unwrap();
        arch_of(s.artifact(), s.metadata(MetaKind::Params).unwrap())
    };
    assert_eq!(read(&whole), Ok(Eagle3Arch { taps: [0; 3], ..a() }));
    let refused = |p: &Parts, what: &str| match read(p) {
        Err(GraftError::Mismatch(why)) => why,
        other => panic!("{what}: {other:?}"),
    };
    // Tensors whose shapes the dimensions are taken from.
    for name in ["mtp.norms", "mtp.moe.experts", "mtp.moe.shared.w1", "mtp.draft_head"] {
        for rank in [0, 1] {
            let mut p = whole.clone();
            p.tensor(name).0.rank = rank;
            let why = refused(&p, name);
            assert!(why.contains(name), "{name} of rank {rank}: {why}");
        }
    }
    // A width that no product holds, nothing at all, more experts to a token than there are, and norms of nothing.
    for (key, value) in [
        ("/head_dim", serde_json::json!(1u64 << 62)),
        ("/n_heads", serde_json::json!(u64::MAX)),
        ("/dsa/topk", serde_json::json!(0)),
        ("/dsa/n_heads", serde_json::json!(0)),
        ("/moe/num_experts_per_tok", serde_json::json!(0)),
        ("/moe/num_experts_per_tok", serde_json::json!(a().experts + 1)),
        ("/moe/routed_scale", serde_json::json!(1e300)),
        ("/norm_eps", serde_json::json!(-1e-5)),
        ("/squared_relu_tanh_clamp_scale", serde_json::json!(0.0)),
    ] {
        let mut p = whole.clone();
        let params = p.meta.iter_mut().find(|m| m.0 == SectionKind::MetaParams).unwrap();
        let mut v: serde_json::Value = serde_json::from_slice(&params.1).unwrap();
        *v.pointer_mut(key).unwrap() = value.clone();
        params.1 = serde_json::to_vec(&v).unwrap();
        refused(&p, &format!("{key} = {value}"));
    }
}

/// A trainer that has a better drafter puts it in the place of the last one, whoever is reading that.
#[test]
fn a_drafter_file_is_identified_by_what_was_read_of_it() {
    use sparkplug_eagle3::inventory::HfOverlay;
    use sparkplug_eagle3::sha256::sha256_file;
    let f = Files::new();
    let a = a();
    let write = |seed, name: &str| f.drafter(&a, DrafterKind::Plain, &fixture::drafter(&a, DrafterKind::Plain, seed), name);
    let (path, next) = (write(1, "best.safetensors"), write(2, "next.safetensors"));
    let (sha256, opened) = (sha256_file(&path).unwrap(), HfOverlay::open(&path, &a).unwrap());
    let gate = opened.read_bytes("mtp_layers.0.gate.weight").unwrap();
    std::fs::rename(next, &path).unwrap();
    assert_ne!(sha256_file(&path).unwrap(), sha256);
    assert_eq!(opened.read_bytes("mtp_layers.0.gate.weight").unwrap(), gate);
    assert_eq!(opened.sha256().unwrap(), sha256);
}

/// The checkpoint with the drafter's tensors in place of its own (those it has: it holds no
/// scales for the matrices the converter stores in INT4).
fn patch_checkpoint(src: &Path, dst: &Path, m: &HashMap<String, Vec<f32>>) {
    std::fs::create_dir_all(dst).unwrap();
    for n in ["params.json", "tekken.json"] {
        std::fs::copy(src.join(n), dst.join(n)).unwrap();
    }
    let name = "consolidated-00001-of-00001.safetensors";
    let b = std::fs::read(src.join(name)).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h = sparkplug_eagle3::inventory::parse_header(&b[8..8 + n]).unwrap();
    let mut replaced = 0;
    let tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = h
        .entries
        .iter()
        .map(|(name, dtype, shape, s, e)| {
            let mut data = b[8 + n + *s as usize..8 + n + *e as usize].to_vec();
            if let Some(v) = m.get(name) {
                replaced += 1;
                data = if dtype == "F32" { v.iter().flat_map(|x| x.to_le_bytes()).collect() } else { sparkplug_core::numerics::f32_to_bf16_bytes(v) };
            }
            (name.clone(), dtype.as_str(), shape.iter().map(|&x| x as u64).collect(), data)
        })
        .collect();
    assert_eq!(replaced, 21, "the checkpoint's MTP tensors the drafter replaces");
    std::fs::write(dst.join(name), encode(&tensors)).unwrap();
}

#[test]
fn a_plain_graft_is_the_conversion_of_the_patched_checkpoint() {
    for recipe in [RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
        let dir = tempfile::tempdir().unwrap();
        let (paths, base) = tiny_fixture(dir.path(), recipe);
        let s = store(&base);
        let a = arch_of(s.artifact(), s.metadata(MetaKind::Params).unwrap()).unwrap();
        let m = fixture::drafter(&a, DrafterKind::Plain, 21);
        let file = dir.path().join("plain.safetensors");
        std::fs::write(&file, fixture::safetensors(&a, DrafterKind::Plain, &m, &[])).unwrap();
        let out = dir.path().join("grafted.splug");
        let mut o = GraftOptions::new(&base, &file, &out);
        o.reproducible = true;
        let r = graft(&o).unwrap();
        // The same checkpoint with these MTP tensors, converted from scratch.
        let ck = dir.path().join("patched-ckpt");
        patch_checkpoint(&paths.checkpoint, &ck, &m);
        let mut c = sparkplug_format::ConvertOptions::new(&ck, dir.path().join("direct.splug"));
        c.w25 = (recipe == RecipeId::W25_INT4_MXFP8).then(|| paths.w25.clone());
        c.shortlist = Some(paths.shortlist.clone());
        c.recipe = recipe;
        c.reproducible = true;
        c.threads = Some(2);
        let direct = sparkplug_format::convert(&c).unwrap();
        assert_eq!(r.payload_blake3, direct.payload_blake3, "{recipe:?}: every payload section digest is the conversion's");
        assert_ne!(r.payload_blake3, r.base_payload_blake3, "the MTP block changed");
        let (g, d) = (Artifact::open(&out).unwrap().0, Artifact::open(&direct.output).unwrap().0);
        assert_eq!(g.tensors.len(), d.tensors.len());
        for t in &d.tensors {
            let x = g.by_name(&t.name).unwrap();
            assert_eq!(
                (x.role, x.layer, x.format, x.shape, x.bytes, x.stride_bytes, x.sub_offsets, x.crc32c, x.flags),
                (t.role, t.layer, t.format, t.shape, t.bytes, t.stride_bytes, t.sub_offsets, t.crc32c, t.flags),
                "{}",
                t.name
            );
        }
        // And the converter's own sampled re-derivation accepts the graft against that checkpoint.
        let v = sparkplug_format::verify(&out, Some(&sparkplug_format::VerifySources { checkpoint: Some(ck.clone()), w25: c.w25.clone() })).unwrap();
        let mtp_sampled = d.tensors.iter().filter(|t| t.name.starts_with("mtp.") && !t.name.contains("indexer") && !t.name.ends_with("router_biases")).count();
        assert!(v.sampled_tensors > 20 && mtp_sampled >= 10, "{v:?}");
        eprintln!("{recipe:?}: verify re-derived {} tensors ({} rows) of the graft from the patched checkpoint", v.sampled_tensors, v.sampled_rows);
    }
}

#[test]
fn the_engine_runs_a_grafted_drafter_and_speculation_stays_lossless() {
    use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, Event, GenerateRequest, HeadConfig, RouterConfig};
    use sparkplug_core::testing::SharedBackend;
    use sparkplug_core::tokenizer::Tokenizer;
    use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let (_, base) = tiny_fixture(dir.path(), RecipeId::W25_INT4_MXFP8);
    let s = store(&base);
    let a = arch_of(s.artifact(), s.metadata(MetaKind::Params).unwrap()).unwrap();
    let file = dir.path().join("plain.safetensors");
    std::fs::write(&file, fixture::safetensors(&a, DrafterKind::Plain, &fixture::drafter(&a, DrafterKind::Plain, 31), &[])).unwrap();
    let out = dir.path().join("grafted.splug");
    let r = graft(&GraftOptions::new(&base, &file, &out)).unwrap();
    assert_eq!(r.plan.replaced.len(), 10);
    assert_ne!(store(&out).tensor(TensorRole::MtpEagle, Some(a.mtp_layer())).unwrap().host, s.tensor(TensorRole::MtpEagle, Some(a.mtp_layer())).unwrap().host);
    let bytes = std::fs::read(&out).unwrap();
    let run = |k: u8| -> (Vec<u32>, Vec<Event>) {
        let store = Arc::new(MemStore::from_bytes(&bytes).unwrap());
        let tok = sparkplug_format::Tekken::from_store(store.as_ref()).unwrap();
        let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
        let ml = arch.mtp.expect("the engine finds the whole drafter").layer;
        for q in arch.required_tensors(RecipeId::W25_INT4_MXFP8).into_iter().filter(|q| q.layer == Some(ml)) {
            let t = store.tensor(q.role, q.layer).unwrap_or_else(|_| panic!("{:?} at {:?}", q.role, q.layer));
            assert_eq!((t.desc.format(), t.desc.dims().to_vec()), (Some(q.format), q.shape.clone()), "{:?} at {:?}", q.role, q.layer);
        }
        let mut shared = SharedBackend::new();
        let pool =
            HostStatePool::new(arch.state_geometry(), PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 }, &mut shared)
                .unwrap();
        let cfg = EngineConfig {
            max_context: 1024,
            max_prefill_rows: 8192,
            queue_capacity: 8,
            default_k: k,
            head: HeadConfig { screen: false, ..Default::default() },
            ..Default::default()
        };
        let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(shared), pool: Box::new(pool) }).unwrap();
        let mut ids = vec![1];
        tok.encode("The quick brown fox jumps over the lazy dog. A tiny model reads the text.", &mut ids);
        let ev = engine.submit(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(ids, 32) }).unwrap().collect_blocking();
        (emitted_tokens(&ev), ev)
    };
    let (k0, _) = run(0);
    let (k2, ev) = run(2);
    assert_eq!(k2.len(), 32);
    assert_eq!(k2, k0, "speculation never changes the tokens");
    match ev.last() {
        Some(Event::Finished { timings, .. }) => assert_eq!(timings.mode, sparkplug_core::telemetry::Mode::Speculative),
        other => panic!("{other:?}"),
    }
}

//! The 3-tap drafter end to end on synthetic tensors with the HF names and layout (ADR-013 gate
//! G-TAP1): HF tensors → `.splug` → loader → reference forward, against the same forward on the HF
//! values directly.
use std::collections::HashMap;

use sparkplug_core::layouts::{int4_decode, mxfp4_expert_decode, mxfp8_decode, ExpertGeom};
use sparkplug_core::numerics::{f32_to_bf16_bytes, round_bf16};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_eagle3::forward::{block, trunk_hidden, unit_rms_bf16, BlockWeights, Expert, Indexer, Mat};
use sparkplug_eagle3::inventory::{file_layout, hf_tensors, Dtype};
use sparkplug_eagle3::splug::{convert, experts, load, Converted, DrafterError};
use sparkplug_eagle3::*;
use sparkplug_format::fixture::Rng;
use sparkplug_format::formats::int4;
use sparkplug_format::image::{desc, ImageBuilder};
use sparkplug_format::tables::{SectionKind, SECTION_HOT};
use sparkplug_format::MemStore;

fn a() -> Eagle3Arch {
    Eagle3Arch::tiny()
}

/// Synthetic HF tensors: BF16 values of a sane scale, norms near 1, and "fresh upward power-of-2"
/// scales (`2^⌈log₂(amax / 448)⌉` per row and 32 columns), as the card describes them.
fn hf(seed: u64, zero_fc: bool) -> HashMap<String, Vec<f32>> {
    let a = a();
    let mut rng = Rng::new(seed);
    let mut m = HashMap::new();
    for t in hf_tensors(&a) {
        if t.dtype == Dtype::F32 {
            continue;
        }
        let n: usize = t.shape.iter().product();
        let v: Vec<f32> = if t.shape.len() == 1 {
            (0..n).map(|_| round_bf16(1.0 + 0.1 * rng.normal())).collect()
        } else if t.name == "mtp_fc_3tap.weight" && zero_fc {
            vec![0.0; n]
        } else {
            let s = 1.0 / (t.shape[1] as f32).sqrt();
            (0..n).map(|_| round_bf16(s * rng.normal())).collect()
        };
        m.insert(t.name.clone(), v);
    }
    for t in hf_tensors(&a).into_iter().filter(|t| t.dtype == Dtype::F32) {
        let w = &m[&t.name.replace(".qscale_weight", ".weight")];
        let k = t.shape[1] * 32;
        let s: Vec<f32> = w
            .chunks(32)
            .map(|g| {
                let amax = g.iter().fold(0f32, |x, v| x.max(v.abs()));
                2f32.powi((amax / 448.0).log2().ceil() as i32)
            })
            .collect();
        assert_eq!(s.len(), t.shape[0] * k / 32);
        m.insert(t.name.clone(), s);
    }
    m
}

/// What the overlay does not carry, as the checkpoint gives it: the indexer, router biases, MXFP4
/// experts, the embedding, the draft head and its shortlist.
struct Frozen {
    indexer: Indexer,
    bias: Vec<f32>,
    experts: Vec<Vec<u8>>,
    embed: Vec<f32>,
    head: Vec<f32>,
    ids: Vec<u32>,
}

fn frozen(seed: u64) -> Frozen {
    let a = a();
    let mut rng = Rng::new(seed);
    let g: ExpertGeom = a.expert;
    let mut experts = Vec::new();
    for _ in 0..a.experts {
        let mut rec = Vec::new();
        rec.extend((0..g.n_mid * g.k_lat / 2).map(|_| rng.next_u64() as u8));
        rec.extend((0..g.n_mid * g.k_lat / 32).map(|_| 117 + (rng.next_u64() % 3) as u8));
        rec.extend((0..g.k_lat * g.n_mid / 2).map(|_| rng.next_u64() as u8));
        rec.extend((0..g.k_lat * g.n_mid / 32).map(|_| 116 + (rng.next_u64() % 4) as u8));
        experts.push(rec);
    }
    let d = a.d_model;
    let mut ids: Vec<u32> = (0..a.vocab as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, rng.next_u64() as usize % (i + 1));
    }
    ids.truncate(a.shortlist);
    // A shortlist is strictly increasing (the artifact rule the loader checks).
    ids.sort_unstable();
    let (ih, idim) = (a.idx_heads, a.idx_dim);
    let mut near = |n: usize, mean: f32, s: f32| -> Vec<f32> { (0..n).map(|_| round_bf16(mean + s * rng.normal())).collect() };
    let s = 1.0 / (d as f32).sqrt();
    let indexer = Indexer {
        wq: Mat::dense(ih * idim, d, near(ih * idim * d, 0.0, s)),
        wk_wp: near((idim + ih) * d, 0.0, s),
        q_norm: [near(d, 1.0, 0.1), near(d, 0.0, 0.1)],
        k_norm: [near(idim, 1.0, 0.1), near(idim, 0.0, 0.1)],
    };
    Frozen {
        indexer,
        bias: (0..a.experts).map(|_| 0.05 * rng.normal()).collect(),
        experts,
        embed: (0..a.vocab * d).map(|_| round_bf16(rng.normal())).collect(),
        head: (0..a.shortlist * d).map(|_| rng.normal() / (d as f32).sqrt()).collect(),
        ids,
    }
}

/// An artifact: the converted overlay and the frozen tensors, experts as MXFP4 or MXFP4-S2.
fn artifact(conv: &[Converted], f: &Frozen, s2: bool) -> Vec<u8> {
    let a = a();
    let l = a.mtp_layer();
    let mut b = ImageBuilder::new(ArchId::NEMOCHONK_NANO, RecipeId::W25_INT4_MXFP8);
    let mtp = b.section(SectionKind::Mtp, 0, SECTION_HOT).unwrap();
    for c in conv {
        b.tensor(mtp, c.desc.clone(), c.bytes.clone()).unwrap();
    }
    let (d, ih, idim, ix) = (a.d_model, a.idx_heads, a.idx_dim, &f.indexer);
    let Mat::Dense { w: wq, .. } = &ix.wq else { unreachable!() };
    let norms = [&ix.q_norm[0][..], &ix.k_norm[0], &ix.q_norm[1], &ix.k_norm[1]].concat();
    for (name, role, shape, v) in [
        ("mtp.dsa.indexer.wq_b", TensorRole::DsaIdxWq, [ih * idim, d], wq),
        ("mtp.dsa.indexer.wk_wp", TensorRole::DsaIdxWkWp, [idim + ih, d], &ix.wk_wp),
        ("mtp.dsa.indexer.norms", TensorRole::MtpIdxNorms, [2, d + idim], &norms),
    ] {
        let mut t = desc(name, role as u16, l, TensorFormat::RawBf16 as u16, &shape.map(|n| n as u32), 2 * v.len() as u64);
        t.stride_bytes = 2 * shape[1] as u64;
        b.tensor(mtp, t, f32_to_bf16_bytes(v)).unwrap();
    }
    let bias: Vec<u8> = f.bias.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.tensor(
        mtp,
        desc("mtp.moe.router_biases", TensorRole::MoeRouterBias as u16, l, TensorFormat::RawF32 as u16, &[a.experts as u32], bias.len() as u64),
        bias,
    )
    .unwrap();
    let head_m = int4::quantize(&f.head, a.shortlist, a.d_model);
    let head = int4::pack(&head_m);
    let mut hd =
        desc("mtp.draft_head", TensorRole::MtpDraftHead as u16, l, TensorFormat::Int4G32T16 as u16, &[a.shortlist as u32, a.d_model as u32], head.len() as u64);
    hd.stride_bytes = sparkplug_core::layouts::int4_stride(a.d_model as u64);
    hd.sub_offsets = int4::sub_offsets(a.d_model as u64);
    hd.group = 32;
    hd.tile_rows = 16;
    b.tensor(mtp, hd, head).unwrap();
    let ids: Vec<u8> = f.ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.tensor(mtp, desc("mtp.shortlist_ids", TensorRole::MtpShortlistIds as u16, l, TensorFormat::RawU32 as u16, &[a.shortlist as u32], ids.len() as u64), ids)
        .unwrap();
    let g = a.expert;
    let (so, stride) = g.mxfp4_sub_offsets();
    let bytes = f.experts.concat();
    let mut ex = desc(
        "mtp.moe.experts",
        TensorRole::MoeExperts as u16,
        l,
        TensorFormat::Mxfp4 as u16,
        &[a.experts as u32, g.n_mid as u32, g.k_lat as u32],
        bytes.len() as u64,
    );
    ex.stride_bytes = stride;
    ex.sub_offsets = so;
    ex.group = 32;
    let (ex, bytes) = if s2 {
        let (d, b2, _) = sparkplug_mxfp4s2::transcode(&ex, &bytes).unwrap();
        (d, b2)
    } else {
        (ex, bytes)
    };
    b.tensor(mtp, ex, bytes).unwrap();
    let emb = b.section(SectionKind::Embed, 0, 0).unwrap();
    let e = f32_to_bf16_bytes(&f.embed);
    b.tensor(
        emb,
        desc("embed.tok", TensorRole::EmbedTok as u16, LAYER_GLOBAL, TensorFormat::RawBf16 as u16, &[a.vocab as u32, a.d_model as u32], e.len() as u64),
        e,
    )
    .unwrap();
    b.build().unwrap()
}

/// The drafter straight from the HF values (BF16 matrices), stacked by hand.
fn from_hf(m: &HashMap<String, Vec<f32>>, f: &Frozen, three_tap: bool) -> DrafterWeights {
    let a = a();
    let (d, q, hd, lat, sh) = (a.d_model, a.dsa_q(), a.head_dim, a.expert.k_lat, a.shared_hidden);
    let b = |n: &str| m[&format!("mtp_layers.0.{n}")].clone();
    let mut qkv = b("attention.wq.weight");
    qkv.extend(b("attention.wk.weight"));
    qkv.extend(b("attention.wv.weight"));
    let head_m = int4::quantize(&f.head, a.shortlist, d);
    DrafterWeights {
        arch: a.clone(),
        fc_3tap: three_tap.then(|| Mat::dense(d, 3 * d, m["mtp_fc_3tap.weight"].clone())),
        block: BlockWeights {
            norm_e: m["mtp_norm_e.weight"].clone(),
            norm_h: m["mtp_norm_h.weight"].clone(),
            attn_norm: b("attention_norm.weight"),
            ffn_norm: b("ffn_norm.weight"),
            shortcut_norm: b("shortcut_moe_pre_norm.weight"),
            out_norm: m["mtp_norm.weight"].clone(),
            eagle: Mat::dense(d, 2 * d, m["mtp_linear.weight"].clone()),
            qkv: Mat::dense(q + 2 * hd, d, qkv),
            indexer: f.indexer.clone(),
            o_proj: Mat::dense(d, q, b("attention.wo.weight")),
            gate: Mat::dense(a.experts, d, b("gate.weight")),
            router_bias: f.bias.clone(),
            latent_down: Mat::dense(lat, d, b("routed_expert_down_proj.weight")),
            latent_norm: b("routed_expert_norm.weight"),
            latent_up: Mat::dense(d, lat, b("routed_expert_up_proj.weight")),
            experts: f.experts.iter().map(|r| mxfp4_expert_decode(r, a.expert)).map(|(w1, w2)| Expert { w1, w2 }).collect(),
            shared_w1: Mat::dense(sh, d, b("shared_experts.w1.weight")),
            shared_w2: Mat::dense(d, sh, b("shared_experts.w2.weight")),
        },
        embed: f.embed.clone(),
        head: Mat::Group(int4_decode(&int4::pack(&head_m), a.shortlist, d)),
        head_ids: Some(f.ids.clone()),
    }
}

/// Trunk rows for a window: readouts and the two tapped mixer inputs, BF16.
fn trunk(seed: u64, rows: usize) -> Vec<(u32, Vec<f32>, Taps)> {
    let a = a();
    let mut rng = Rng::new(seed);
    (0..rows)
        .map(|_| {
            let v = |rng: &mut Rng| (0..a.d_model).map(|_| round_bf16(rng.normal())).collect::<Vec<f32>>();
            let (xa0, xa1, fin) = (v(&mut rng), v(&mut rng), v(&mut rng));
            let tok = (rng.next_u64() % a.vocab as u64) as u32;
            let t = Taps::capture(&xa0, &xa1, &fin, a.eps);
            (tok, fin, t)
        })
        .collect()
}

fn run(w: &DrafterWeights, rows: &[(u32, Vec<f32>, Taps)], k: usize) -> Vec<BlockOut> {
    let tr: Vec<TrunkRow> = rows.iter().map(|(t, fin, taps)| TrunkRow { token: *t, fin, taps: Some(taps) }).collect();
    draft(w, &mut DraftKv::default(), &tr, k)
}

fn bits(o: &[BlockOut]) -> Vec<(u32, Vec<u32>, Vec<u32>)> {
    o.iter().map(|b| (b.token, b.normed.iter().map(|v| v.to_bits()).collect(), b.logits.iter().map(|v| v.to_bits()).collect())).collect()
}

#[test]
fn the_loader_reads_the_hf_layout_exactly() {
    // Every matrix RAW_BF16: the artifact holds the HF values, so the loaded drafter is the
    // hand-stacked one and the drafts agree to the bit.
    let (m, f) = (hf(1, false), frozen(2));
    let conv = convert(&a(), Precision::Bf16, &m).unwrap();
    assert!(conv.iter().all(|c| c.desc.flags & 1 == 1), "every BF16 tensor is lossless");
    let store = MemStore::from_bytes(&artifact(&conv, &f, false)).unwrap();
    let w = load(&store, &a()).unwrap();
    let want = from_hf(&m, &f, true);
    assert_eq!(w.block, want.block);
    assert_eq!(w.fc_3tap, want.fc_3tap);
    assert_eq!(w, want);
    let rows = trunk(3, 3);
    assert_eq!(bits(&run(&w, &rows, 4)), bits(&run(&want, &rows, 4)));
}

#[test]
fn the_production_artifact_matches_its_own_quantized_tensors() {
    // INT4 / MXFP8 as the converter writes the MTP block: decoding through the artifact equals
    // decoding the converted bytes directly, and the drafts agree to the bit.
    let (m, f) = (hf(4, false), frozen(5));
    let conv = convert(&a(), Precision::Production, &m).unwrap();
    let store = MemStore::from_bytes(&artifact(&conv, &f, false)).unwrap();
    let w = load(&store, &a()).unwrap();
    let by = |n: &str| conv.iter().find(|c| c.desc.name == n).unwrap();
    let (d, q, hd) = (a().d_model, a().dsa_q(), a().head_dim);
    assert_eq!(w.fc_3tap, Some(Mat::Group(int4_decode(&by("mtp.eagle3.fc_3tap").bytes, d, 3 * d))));
    assert_eq!(w.block.qkv, Mat::Group(mxfp8_decode(&by("mtp.dsa.qkv_proj").bytes, q + 2 * hd, d)));
    let mut want = from_hf(&m, &f, true);
    want.fc_3tap = w.fc_3tap.clone();
    for (slot, name) in [
        (&mut want.block.eagle, "mtp.eagle"),
        (&mut want.block.qkv, "mtp.dsa.qkv_proj"),
        (&mut want.block.o_proj, "mtp.dsa.o_proj"),
        (&mut want.block.latent_down, "mtp.moe.latent_down"),
        (&mut want.block.latent_up, "mtp.moe.latent_up"),
        (&mut want.block.shared_w1, "mtp.moe.shared.w1"),
        (&mut want.block.shared_w2, "mtp.moe.shared.w2"),
    ] {
        let c = by(name);
        let (n, k) = (c.desc.shape[0] as usize, c.desc.shape[1] as usize);
        *slot = match c.desc.format() {
            Some(TensorFormat::Int4G32T16) => Mat::Group(int4_decode(&c.bytes, n, k)),
            _ => Mat::Group(mxfp8_decode(&c.bytes, n, k)),
        };
    }
    assert_eq!(w, want);
    let rows = trunk(6, 3);
    let (p, r) = (run(&w, &rows, 3), run(&from_hf(&m, &f, true), &rows, 3));
    assert_eq!(bits(&p), bits(&run(&want, &rows, 3)));
    // Against the BF16 drafter the quantized one differs, but only by quantization.
    let dmax = p[0].logits.iter().zip(&r[0].logits).fold(0f32, |x, (a, b)| x.max((a - b).abs()));
    assert!(dmax > 0.0 && dmax < 0.5, "{dmax}");
}

#[test]
fn a_zero_fusion_matrix_is_the_plain_mtp_drafter_bit_for_bit() {
    // fc_3tap is a zero-initialised residual: with fc = 0, the 3-tap drafter is the drafter it
    // was trained from, whatever the taps hold.
    let (m, f) = (hf(7, true), frozen(8));
    let w3 = from_hf(&m, &f, true);
    let w0 = from_hf(&m, &f, false);
    let rows = trunk(9, 4);
    assert_eq!(bits(&run(&w3, &rows, 3)), bits(&run(&w0, &rows, 3)));
    // With a non-zero fc the taps change the drafts' inputs (and, here, the outputs).
    let w = from_hf(&hf(7, false), &f, true);
    let tr = TrunkRow { token: rows[0].0, fin: &rows[0].1, taps: Some(&rows[0].2) };
    assert_ne!(trunk_hidden(&w, &tr), rows[0].1);
    assert_ne!(bits(&run(&w, &rows, 3)), bits(&run(&w0, &rows, 3)));
}

#[test]
fn mxfp4_s2_drafter_experts_change_nothing() {
    let (m, f) = (hf(10, false), frozen(11));
    let conv = convert(&a(), Precision::Production, &m).unwrap();
    let w4 = load(&MemStore::from_bytes(&artifact(&conv, &f, false)).unwrap(), &a()).unwrap();
    let ws2 = load(&MemStore::from_bytes(&artifact(&conv, &f, true)).unwrap(), &a()).unwrap();
    assert_eq!(w4, ws2, "the decoded experts are bit-identical");
    let rows = trunk(12, 3);
    assert_eq!(bits(&run(&w4, &rows, 3)), bits(&run(&ws2, &rows, 3)));
}

/// The experts of format 22 are read through their packed scales, so a record in which those are not what its
/// exponents pack to, or a descriptor that has them somewhere else, is no drafter.
#[test]
fn a_drafter_whose_packed_scales_are_damaged_is_refused() {
    let (m, f) = (hf(18, false), frozen(19));
    let conv = convert(&a(), Precision::Production, &m).unwrap();
    let store = MemStore::from_bytes(&artifact(&conv, &f, true)).unwrap();
    let v = store.tensor(TensorRole::MoeExperts, Some(a().mtp_layer())).unwrap();
    let lay = sparkplug_mxfp4s2::validate_desc(v.desc).unwrap();
    assert_eq!(v.desc.format(), Some(TensorFormat::Mxfp4S2));
    assert_eq!(experts(&v, &a()).unwrap().len(), a().experts);
    let refused = |v: &TensorView, what: &str| {
        let Err(DrafterError::Format(why)) = experts(v, &a()) else { panic!("{what}: not refused") };
        assert!(why.contains("S2"), "{what}: {why}");
    };
    // One bit of the last record: in each part of the region, in the zeros behind it, and in either plane of
    // exponents that the region repeats.
    let last = v.host.len() - lay.record_bytes as usize;
    for at in [lay.s1_words, lay.s1_words + 7, lay.s2_bases, lay.s2_deltas, lay.s2_end - 1, lay.s2_end, lay.sub_offsets[1], lay.sub_offsets[3]] {
        let mut host = v.host.to_vec();
        host[last + at as usize] ^= 1;
        // W2's rows are far ones here (no 128 blocks), which have nothing to say of their exponents.
        if at == lay.sub_offsets[3] {
            assert!(experts(&TensorView { host: &host, ..v }, &a()).is_ok());
        } else {
            refused(&TensorView { host: &host, ..v }, &format!("byte {at}"));
        }
    }
    type Change = fn(&mut TensorDesc);
    let changes: [(&str, Change); 4] = [
        ("no S2 region", |d| d.aux = 0),
        ("the region a line further on", |d| d.aux += 128),
        ("the records of MXFP4", |d| d.stride_bytes = d.aux),
        ("other planes", |d| d.sub_offsets[1] += 128),
    ];
    for (what, change) in changes {
        let mut desc = v.desc.clone();
        change(&mut desc);
        refused(&TensorView { desc: &desc, ..v }, what);
    }
}

#[test]
fn chained_drafts_pair_the_block_s_output_and_drop_their_kv_rows() {
    let (m, f) = (hf(13, false), frozen(14));
    let w = from_hf(&m, &f, true);
    let rows = trunk(15, 2);
    let tr: Vec<TrunkRow> = rows.iter().map(|(t, fin, taps)| TrunkRow { token: *t, fin, taps: Some(taps) }).collect();
    let mut kv = DraftKv::default();
    let out = draft(&w, &mut kv, &tr, 3);
    assert_eq!(out.len(), 3);
    assert_eq!(kv.len(), 2, "only the trunk rows' KV entries remain");
    // By hand: row 0, row 1 (the commit row) with h_fused, then two passes on the block's output.
    let mut kv2 = DraftKv::default();
    block(&w, &mut kv2, tr[0].token, &trunk_hidden(&w, &tr[0]));
    let d0 = block(&w, &mut kv2, tr[1].token, &trunk_hidden(&w, &tr[1]));
    let d1 = block(&w, &mut kv2, d0.token, &d0.normed);
    let d2 = block(&w, &mut kv2, d1.token, &d1.normed);
    assert_eq!(bits(&out), bits(&[d0, d1, d2]));
    // The shortlist maps head rows to tokens.
    assert!(out.iter().all(|o| f.ids.contains(&o.token)));
}

#[test]
fn the_loader_refuses_a_drafter_whose_taps_the_trunk_does_not_capture() {
    let (m, f) = (hf(16, false), frozen(17));
    let mut other = a();
    other.taps = [2, 4, 5];
    let conv = convert(&other, Precision::Production, &m).unwrap();
    let store = MemStore::from_bytes(&artifact(&conv, &f, false)).unwrap();
    assert!(matches!(load(&store, &a()), Err(DrafterError::Taps(_))));
    // A missing HF tensor or a non-power-of-two scale is a conversion error.
    let mut m2 = m.clone();
    m2.remove("mtp_fc_3tap.weight");
    assert!(matches!(convert(&a(), Precision::Production, &m2), Err(DrafterError::Missing(_))));
    let mut m3 = m;
    m3.get_mut("mtp_linear.qscale_weight").unwrap()[0] = 0.3;
    assert!(matches!(convert(&a(), Precision::Production, &m3), Err(DrafterError::Format(_))));
}

#[test]
fn the_hf_layout_of_the_tiny_drafter_is_a_safetensors_file_the_reader_accepts() {
    // The tiny drafter written as a SafeTensors file in the published order, read back through
    // the header check and the tensor reader.
    let a = a();
    let m = hf(18, false);
    let tensors: Vec<(String, &str, Vec<u64>, Vec<u8>)> = file_layout(&a)
        .into_iter()
        .map(|(t, _, _)| {
            let v = &m[&t.name];
            let bytes = match t.dtype {
                Dtype::Bf16 => f32_to_bf16_bytes(v),
                Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            (t.name.clone(), t.dtype.name(), t.shape.iter().map(|&s| s as u64).collect(), bytes)
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("sparkplug-eagle3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("eagle3_tiny.safetensors");
    std::fs::write(&p, sparkplug_format::convert::safetensors::encode(&tensors)).unwrap();
    let o = sparkplug_eagle3::inventory::HfOverlay::open(&p, &a).unwrap();
    for t in hf_tensors(&a) {
        assert_eq!(o.read_f32(&t.name).unwrap(), m[&t.name], "{}", t.name);
    }
    let conv = convert(&a, Precision::Production, &o).unwrap();
    assert_eq!(conv.len(), 12);
    std::fs::remove_dir_all(&dir).unwrap();
    // u(·) of a tap is what the capture stores.
    let x: Vec<f32> = m["mtp_norm.weight"].clone();
    assert_eq!(Taps::capture(&x, &x, &x, a.eps).t0, unit_rms_bf16(&x, a.eps));
}

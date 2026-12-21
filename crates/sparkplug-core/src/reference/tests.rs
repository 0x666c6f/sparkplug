//! Seam S2 tests of the reference backend: each kernel family through `Backend::launch`.
use super::*;
use crate::geometry::{kv_row_bytes, GdpGeom, GroupsLayout};
use crate::numerics::{f32_to_bf16_bytes, f32_to_f16_bytes};
use crate::weights::TensorFormat;

fn buf(b: &mut ReferenceBackend, bytes: u64) -> Dev {
    b.alloc(bytes, MemClass::Scratch).unwrap().dev
}
fn bf16_buf(b: &mut ReferenceBackend, v: &[f32]) -> Dev {
    let d = buf(b, v.len() as u64 * 2);
    b.write(d, &f32_to_bf16_bytes(v)).unwrap();
    d
}
fn f32_buf(b: &mut ReferenceBackend, v: &[f32]) -> Dev {
    let d = buf(b, v.len() as u64 * 4);
    b.mem_mut().put_f32(d, v).unwrap();
    d
}
fn bf16_weight(b: &mut ReferenceBackend, n: u32, k: u32, v: &[f32]) -> SpkWeight {
    let dev = bf16_buf(b, v);
    SpkWeight { dev, bytes: v.len() as u64 * 2, format: TensorFormat::RawBf16 as u32, n, k, stride_bytes: k as u64 * 2, ..Default::default() }
}
fn ctl_buf(b: &mut ReferenceBackend, c: &SpkStepCtl) -> Dev {
    let d = b.alloc(512, MemClass::Control).unwrap().dev;
    b.write(d, &c.to_bytes()).unwrap();
    d
}
fn read_ctl(b: &ReferenceBackend, d: Dev) -> SpkStepCtl {
    SpkStepCtl::from_bytes(&b.mem().read(d, 512).unwrap())
}

#[test]
fn k01_copies_the_embedding_row_into_all_three_streams() {
    let mut b = ReferenceBackend::new();
    let table: Vec<f32> = (0..12).map(|i| i as f32).collect(); // V=3, d=4
    let t = bf16_weight(&mut b, 3, 4, &table);
    let mut c = SpkStepCtl::default();
    c.window_ids[0] = 2;
    let ctl = ctl_buf(&mut b, &c);
    let streams = buf(&mut b, 3 * 4 * 2);
    let plain = buf(&mut b, 8);
    b.launch(&KernelCall::EmbedGather(&SpkEmbedGatherArgs { ctl, ids: 0, table: t, streams, plain, rows: 1, d_model: 4 })).unwrap();
    assert_eq!(b.mem().bf16(streams, 12).unwrap(), vec![8., 9., 10., 11., 8., 9., 10., 11., 8., 9., 10., 11.]);
    assert_eq!(b.mem().bf16(plain, 4).unwrap(), vec![8., 9., 10., 11.]);
    // Out-of-vocabulary ids are rejected, not read out of bounds.
    let ids = buf(&mut b, 4);
    b.mem_mut().put_u32(ids, &[3]).unwrap();
    assert!(b.launch(&KernelCall::EmbedGather(&SpkEmbedGatherArgs { ctl, ids, table: t, streams, plain, rows: 1, d_model: 4 })).is_err());
}

#[test]
fn k02_writes_then_reads_the_wide_residual() {
    let mut b = ReferenceBackend::new();
    // d = 2; streams s0 = [1, 1], s1 = [2, 2], s2 = [0, 0]; update u = [1, -1].
    let streams = bf16_buf(&mut b, &[1., 1., 2., 2., 0., 0.]);
    let update = bf16_buf(&mut b, &[1., -1.]);
    let w = bf16_buf(&mut b, &[1., 2.]);
    let out = buf(&mut b, 4);
    let a = SpkResidNormArgs {
        streams,
        update,
        out_a: out,
        write_gain: [1.0, 0.0, 0.5],
        retain: [1.0, 0.5, 1.0],
        read_a: [1.0, 0.0, 0.0],
        weight_a: w,
        eps: 0.0,
        ops: SPK_RN_WRITE | SPK_RN_READ_A,
        rows: 1,
        d_model: 2,
        ..Default::default()
    };
    b.launch(&KernelCall::ResidNorm(&a)).unwrap();
    // s0 = [2, 0], s1 = [1, 1], s2 = [0.5, -0.5]; mix = s0 = [2, 0]; rms = sqrt(2); out = [√2, 0]·[1, 2].
    assert_eq!(b.mem().bf16(streams, 6).unwrap(), vec![2., 0., 1., 1., 0.5, -0.5]);
    let o = b.mem().bf16(out, 2).unwrap();
    assert!((o[0] - std::f32::consts::SQRT_2).abs() < 1e-2 && o[1] == 0.0, "{o:?}");
}

#[test]
fn k03_linear_epilogues() {
    let mut b = ReferenceBackend::new();
    // W = [[1, 2], [3, 4]], x = [1, 1] → y = [3, 7].
    let w = bf16_weight(&mut b, 2, 2, &[1., 2., 3., 4.]);
    let x = bf16_buf(&mut b, &[1., 1.]);
    let y = buf(&mut b, 8);
    let add = bf16_buf(&mut b, &[10., 20.]);
    let mut a = SpkLinearArgs { w, x, y, add, rows: 1, epilogue: SPK_EPI_F32, ..Default::default() };
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    assert_eq!(b.mem().f32s(y, 2).unwrap(), vec![3., 7.]);
    a.epilogue = SPK_EPI_ADD_BF16;
    b.launch(&KernelCall::LinearPrefill(&a)).unwrap();
    assert_eq!(b.mem().bf16(y, 2).unwrap(), vec![13., 27.]);
    a.epilogue = SPK_EPI_CLAMPED_RELU2_BF16;
    a.clamp = 16.0;
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    let r = b.mem().bf16(y, 2).unwrap();
    // 16·tanh(3/16) = 2.9658 → bf16 2.96875 → squared ≈ 8.81.
    assert!((r[0] - 8.8125).abs() < 0.05, "{r:?}");
}

#[test]
fn k03_wht64_epilogue_rotates_and_stores_fp16() {
    let mut b = ReferenceBackend::new();
    // W = I_64 (as a [64, 32·2] slice: identity on the first 64 columns), x = e_0.
    let k = 64;
    let mut wv = vec![0.0; 64 * k];
    for i in 0..64 {
        wv[i * k + i] = 1.0;
    }
    let w = bf16_weight(&mut b, 64, k as u32, &wv);
    let mut xv = vec![0.0; k];
    xv[0] = 1.0;
    let x = bf16_buf(&mut b, &xv);
    let y = buf(&mut b, 128);
    b.launch(&KernelCall::LinearDecode(&SpkLinearArgs { w, x, y, rows: 1, epilogue: SPK_EPI_WHT64_HALF, wht_sign_mask: 1, ..Default::default() })).unwrap();
    // sign bit 0 set flips e_0; H(−e_0)/8 = −1/8 everywhere.
    assert!(b.mem().f16(y, 64).unwrap().iter().all(|&v| v == -0.125));
}

#[test]
fn k05_selects_prunes_renormalises_and_groups() {
    let mut b = ReferenceBackend::new();
    // 4 experts, top 3; logits chosen so σ = [0.9, 0.5, 0.1, 0.7] roughly; bias favours expert 2.
    let lg = [2.197_224_5f32, 0.0, -2.197_224_5, 0.847_298];
    let logits_in = f32_buf(&mut b, &lg);
    let bias = f32_buf(&mut b, &[0.0, 0.0, 0.5, 0.0]);
    let ids = buf(&mut b, 12);
    let weights = buf(&mut b, 12);
    let lay = GroupsLayout::new(4, 1, 3);
    let groups = buf(&mut b, lay.bytes());
    let gate = SpkWeight { n: 4, k: 0, ..Default::default() };
    let a = SpkRouterArgs {
        gate,
        bias,
        logits_in,
        ids,
        weights,
        groups,
        routed_scale: 2.0,
        cum_mass: 0.6,
        top_k: 3,
        min_k: 1,
        prune: 1,
        rows: 1,
        ..Default::default()
    };
    b.launch(&KernelCall::RouterTopk(&a)).unwrap();
    // keys: e0 0.9, e1 0.5, e2 0.6, e3 0.7 → selected e0, e3, e2 (key order).
    // by weight: e0 0.9, e3 0.7, e2 0.1; mass before e3 = 0.9/1.7 = 0.53 < 0.6 keep; before e2 = 1.0 → prune.
    assert_eq!(b.mem().i32s(ids, 3).unwrap(), vec![0, 3, -1]);
    let w = b.mem().f32s(weights, 3).unwrap();
    assert!((w[0] - 2.0 * 0.9 / 1.6).abs() < 1e-5 && (w[1] - 2.0 * 0.7 / 1.6).abs() < 1e-5 && w[2] == 0.0, "{w:?}");
    let g = k05::read_groups(b.mem(), groups, 4, 1, 3).unwrap();
    assert_eq!(g.iter().map(|x| (x.0, x.1.len())).collect::<Vec<_>>(), vec![(0, 1), (3, 1)]);
    assert_eq!((g[1].1[0].0, g[1].1[0].1), (0, 1));
}

fn gdp_setup(b: &mut ReferenceBackend, g: &GdpGeom, d: usize, rows: usize, entries: u32) -> (SpkGdpDecodeArgs, Dev) {
    let width = (g.conv_channels() + g.o_dim()) as usize;
    let f = |i: usize, s: f32| ((i * 2654435761) % 1000) as f32 / 1000.0 * s - s / 2.0;
    let u = bf16_buf(b, &(0..rows * width).map(|i| f(i, 2.0)).collect::<Vec<_>>());
    let x = bf16_buf(b, &(0..rows * d).map(|i| f(i + 7, 1.0)).collect::<Vec<_>>());
    let nrow = (g.heads + g.heads * g.householder) as usize;
    let decay_beta = bf16_buf(b, &(0..nrow * d).map(|i| f(i + 3, 0.5)).collect::<Vec<_>>());
    let conv = bf16_buf(b, &(0..g.conv_channels() as usize * 4).map(|i| f(i + 5, 1.0)).collect::<Vec<_>>());
    let dp = bf16_buf(b, &(0..2 * g.heads as usize).map(|i| f(i + 11, 1.0)).collect::<Vec<_>>());
    let on = bf16_buf(b, &(0..g.o_dim() as usize).map(|i| 1.0 + f(i, 0.2)).collect::<Vec<_>>());
    let out = buf(b, (rows * g.o_dim() as usize * 2) as u64);
    let ring = buf(b, entries as u64 * g.state_bytes());
    let sv = SpkSlotView { ring, ring_entries: entries, recurrent_bytes: g.state_bytes(), ..Default::default() };
    let slot = buf(b, 288);
    b.write(slot, &sv.to_bytes()).unwrap();
    let a = SpkGdpDecodeArgs {
        u,
        x,
        out,
        decay_beta,
        conv,
        decay_params: dp,
        o_norm_weight: on,
        slot,
        rows: rows as u32,
        heads: g.heads,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        householder: g.householder,
        d_model: d as u32,
        ..Default::default()
    };
    (a, ring)
}

#[test]
fn p11_gdp_prefill_state_is_bit_identical_to_repeated_decode_steps() {
    let g = GdpGeom { heads: 2, key_dim: 16, value_dim: 8, householder: 3 };
    let (d, rows) = (32usize, 70usize);
    let width = (g.conv_channels() + g.o_dim()) as u64;
    // Prefill: all rows in one pass from entry 0 into entry 1, with a checkpoint at 64.
    let mut bp = ReferenceBackend::new();
    let (a, ring_p) = gdp_setup(&mut bp, &g, d, rows, 4);
    let bitmap = buf(&mut bp, 16);
    bp.write(bitmap, &1u128.to_le_bytes()).unwrap();
    let cks = buf(&mut bp, g.state_bytes());
    let pa = SpkGdpPrefillArgs {
        u: a.u,
        x: a.x,
        out: a.out,
        decay_beta: a.decay_beta,
        conv: a.conv,
        decay_params: a.decay_params,
        o_norm_weight: a.o_norm_weight,
        slot: a.slot,
        ring_in: 0,
        ring_out: 1,
        checkpoint_bitmap: bitmap,
        checkpoint_out: cks,
        start_position: 0,
        rows: rows as u32,
        heads: g.heads,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        householder: g.householder,
        d_model: d as u32,
        ..Default::default()
    };
    bp.launch(&KernelCall::GdpPrefill(&pa)).unwrap();
    // Decode: one row per step, advancing ring_base as verify_commit would.
    let mut bd = ReferenceBackend::new();
    let (a2, ring_d) = gdp_setup(&mut bd, &g, d, rows, 4);
    let ctl = ctl_buf(&mut bd, &SpkStepCtl::default());
    let mut at64 = vec![];
    for r in 0..rows as u64 {
        let c = SpkStepCtl { ring_base: (r % 4) as u32, ..Default::default() };
        bd.write(ctl, &c.to_bytes()).unwrap();
        let step = SpkGdpDecodeArgs { u: a2.u + r * width * 2, x: a2.x + r * d as u64 * 2, out: a2.out + r * g.o_dim() as u64 * 2, ctl, rows: 1, ..a2 };
        bd.launch(&KernelCall::GdpDecode(&step)).unwrap();
        if r == 63 {
            at64 = bd.mem().read(ring_d + ((r + 1) % 4) * g.state_bytes(), g.state_bytes() as usize).unwrap();
        }
    }
    let final_d = bd.mem().read(ring_d + (rows as u64 % 4) * g.state_bytes(), g.state_bytes() as usize).unwrap();
    let final_p = bp.mem().read(ring_p + g.state_bytes(), g.state_bytes() as usize).unwrap();
    assert_eq!(final_p, final_d, "final state differs");
    assert_eq!(bp.mem().read(cks, g.state_bytes() as usize).unwrap(), at64, "checkpoint at 64 differs");
    let n = rows * g.o_dim() as usize;
    assert_eq!(bp.mem().read(a.out, n * 2).unwrap(), bd.mem().read(a2.out, n * 2).unwrap(), "outputs differ");
    assert!(final_p.iter().any(|&v| v != 0));
}

#[test]
fn k11_k12_single_visible_position_attends_to_its_own_value() {
    let mut b = ReferenceBackend::new();
    let (qh, hd, ih, idim, d) = (2usize, 32usize, 2usize, 16usize, 8usize);
    let kvb = kv_row_bytes(hd as u32) as u64;
    let kv = buf(&mut b, 4 * kvb);
    let ik = buf(&mut b, 4 * 20);
    let mut sv = SpkSlotView { capacity_tokens: 4, kv_layers: 1, ..Default::default() };
    sv.kv_rows[0] = kv;
    sv.index_keys[0] = ik;
    let slot = buf(&mut b, 288);
    b.write(slot, &sv.to_bytes()).unwrap();
    // qkv = [q (64) | k (32) | v (32)], v = 0.5, 1.0, … exactly representable.
    let mut row = vec![0.25f32; qh * hd + hd];
    row.extend((0..hd).map(|i| (i % 4) as f32 * 0.5));
    let qkv = bf16_buf(&mut b, &row);
    let x = bf16_buf(&mut b, &(0..d).map(|i| i as f32 * 0.1).collect::<Vec<_>>());
    let wk_wp = bf16_weight(&mut b, (idim + ih) as u32, d as u32, &(0..(idim + ih) * d).map(|i| (i % 5) as f32 * 0.1).collect::<Vec<_>>());
    let q_norm = bf16_buf(&mut b, &[vec![1.0; d], vec![0.0; d]].concat());
    let k_norm = bf16_buf(&mut b, &[vec![1.0; idim], vec![0.0; idim]].concat());
    let head_w = buf(&mut b, 8);
    let x_ln = buf(&mut b, d as u64 * 2);
    let q_idx = bf16_buf(&mut b, &vec![0.1; ih * idim]);
    let sel = buf(&mut b, 4 * 4);
    let a = SpkDsaIndexArgs {
        qkv,
        x,
        q_idx,
        wk_wp,
        q_norm,
        k_norm,
        head_w,
        x_ln,
        sel,
        slot,
        start_position: 0,
        ops: SPK_DSA_APPEND | SPK_DSA_TOPK,
        rows: 1,
        kv_layer: 0,
        topk: 4,
        q_heads: qh as u32,
        head_dim: hd as u32,
        idx_heads: ih as u32,
        idx_dim: idim as u32,
        ..Default::default()
    };
    b.launch(&KernelCall::DsaIndex(&a)).unwrap();
    assert_eq!(b.mem().i32s(sel, 4).unwrap(), vec![0, -1, -1, -1]);
    let out = buf(&mut b, (qh * hd * 2) as u64);
    b.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs {
        qkv,
        sel,
        out,
        slot,
        rows: 1,
        kv_layer: 0,
        heads: qh as u32,
        head_dim: hd as u32,
        topk: 4,
        ..Default::default()
    }))
    .unwrap();
    let o = b.mem().bf16(out, qh * hd).unwrap();
    let want: Vec<f32> = (0..hd).map(|i| (i % 4) as f32 * 0.5).collect();
    assert_eq!(&o[..hd], &want[..]);
    assert_eq!(&o[hd..], &want[..]);
    // LayerNorm with unit weight and zero bias leaves zero mean.
    let xl = b.mem().bf16(x_ln, d).unwrap();
    assert!(xl.iter().sum::<f32>().abs() < 1e-2);
}

#[test]
fn k11_topk_keeps_the_highest_scores_in_position_order() {
    let mut b = ReferenceBackend::new();
    let (ih, idim) = (1usize, 16usize);
    let ik = buf(&mut b, 8 * 20);
    // Keys: position s has key = s·e_0 (scale 1/32 keeps codes exact): score grows with s, except 5.
    for s in 0..8u64 {
        let mut rec = vec![0u8; 20];
        let val = if s == 5 { 0.0 } else { s as f32 };
        rec[0] = crate::numerics::f32_to_e4m3(val);
        rec[16..20].copy_from_slice(&1.0f32.to_le_bytes());
        b.write(ik + s * 20, &rec).unwrap();
    }
    let mut sv = SpkSlotView { capacity_tokens: 8, kv_layers: 1, ..Default::default() };
    sv.index_keys[0] = ik;
    sv.kv_rows[0] = buf(&mut b, 8 * 72);
    let slot = buf(&mut b, 288);
    b.write(slot, &sv.to_bytes()).unwrap();
    let mut q = vec![0.0; idim];
    q[0] = 1.0;
    let q_idx = bf16_buf(&mut b, &q);
    let head_w = f32_buf(&mut b, &[1.0]);
    let sel = buf(&mut b, 3 * 4);
    let a = SpkDsaIndexArgs {
        q_idx,
        head_w,
        sel,
        slot,
        start_position: 7,
        ops: SPK_DSA_TOPK,
        rows: 1,
        topk: 3,
        q_heads: 1,
        head_dim: 32,
        idx_heads: ih as u32,
        idx_dim: idim as u32,
        ..Default::default()
    };
    b.launch(&KernelCall::DsaIndex(&a)).unwrap();
    assert_eq!(b.mem().i32s(sel, 3).unwrap(), vec![4, 6, 7]);
}

#[test]
fn k13_full_head_with_argmax_through_a_shortlist() {
    let mut b = ReferenceBackend::new();
    let head = bf16_weight(&mut b, 3, 2, &[1., 0., 0., 1., 1., 1.]);
    let x = bf16_buf(&mut b, &[2., -1.]);
    let logits = buf(&mut b, 12);
    let argmax_out = buf(&mut b, 4);
    let shortlist = buf(&mut b, 12);
    b.mem_mut().put_u32(shortlist, &[100, 200, 300]).unwrap();
    let ctl = ctl_buf(&mut b, &SpkStepCtl::default());
    let a = SpkHeadArgs { head, x, logits, argmax_out, shortlist, ctl, ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, rows: 1, ..Default::default() };
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    assert_eq!(b.mem().f32s(logits, 3).unwrap(), vec![2., -1., 1.]);
    assert_eq!(b.mem().u32s(argmax_out, 1).unwrap(), vec![100]);
}

#[test]
fn k14_greedy_sample_and_verify_advances_the_control_block() {
    let mut b = ReferenceBackend::new();
    let logits = f32_buf(&mut b, &[0.0, 3.0, 1.0, 3.0]);
    let sampled = buf(&mut b, 4);
    let mut c = SpkStepCtl { position: 9, context_len: 9, ring_base: 1, n_stop_ids: 1, ..Default::default() };
    c.stop_ids[0] = 1;
    let ctl = ctl_buf(&mut b, &c);
    b.launch(&KernelCall::SampleVerify(&SpkSampleArgs {
        ctl,
        logits,
        sampled,
        ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
        rows: 1,
        vocab: 4,
        ring_entries: 4,
        ..Default::default()
    }))
    .unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!((c.emit_ids[0], c.n_emit, c.position, c.context_len, c.ring_base), (1, 1, 10, 10, 2));
    assert_eq!(c.flags_out & CTL_STOP_HIT, CTL_STOP_HIT);
}

#[test]
fn k06_w25_single_route_matches_a_hand_decoded_expert() {
    // One expert, n_mid = 64, k_lat = 64; all codes 3 (+1.5107), all scales 1 → W1 = 1.5107·J.
    let mut b = ReferenceBackend::new();
    let geom = crate::layouts::ExpertGeom { n_mid: 64, k_lat: 64 };
    let (so, rec) = geom.w25_sub_offsets();
    let mut r = vec![0xFFu8; rec as usize];
    let one = f32_to_f16_bytes(&[1.0]);
    for p in [so[1] as usize..so[2] as usize, so[3] as usize..rec as usize] {
        for o in p.step_by(2) {
            r[o..o + 2].copy_from_slice(&one);
        }
    }
    let dev = buf(&mut b, rec);
    b.write(dev, &r).unwrap();
    let experts =
        SpkWeight { dev, bytes: rec, format: TensorFormat::W25Q2 as u32, n: 64, k: 64, stride_bytes: rec, sub_offsets: so, aux: 0, ..Default::default() };
    let lay = GroupsLayout::new(1, 1, 1);
    let groups = buf(&mut b, lay.bytes());
    let m = b.mem_mut();
    m.put_i32(groups, &[1]).unwrap();
    m.put_i32(groups + lay.expert_off(), &[0]).unwrap();
    m.put_i32(groups + lay.count_off(), &[1]).unwrap();
    m.put_i32(groups + lay.token_off(), &[0]).unwrap();
    m.put_i32(groups + lay.slot_off(), &[0]).unwrap();
    m.put_f32(groups + lay.weight_off(), &[0.5]).unwrap();
    // a = e_0 / 1.5107 → W1·a = 1 for every hidden unit; relu2 clamp(1) ≈ 0.9987; ×0.25.
    let mut av = vec![0.0f32; 64];
    av[0] = 1.0 / 1.510_742_2;
    let a = buf(&mut b, 128);
    b.write(a, &f32_to_f16_bytes(&av)).unwrap();
    let y = buf(&mut b, 64 * 4);
    let out = buf(&mut b, 128);
    let nw = bf16_buf(&mut b, &[1.0; 64]);
    b.launch(&KernelCall::W25Decode(&SpkExpertArgs {
        experts,
        a,
        groups,
        y,
        out,
        latent_norm_weight: nw,
        eps: 1e-5,
        clamp: 16.0,
        rows: 1,
        top_k: 1,
        ..Default::default()
    }))
    .unwrap();
    let yv = b.mem().f32s(y, 64).unwrap();
    // h_i ≈ 0.25·c (c = (16 tanh(1/16))² ≈ 0.99740); with sign mask 0, WHT of a constant vector puts
    // 64·h/8 = 8h into element 0 and zero elsewhere; W2 row = 1.5107 everywhere → y = 1.5107·8h·w·4.
    let c = (16.0f32 * (1.0f32 / 16.0).tanh()).powi(2);
    let h0 = crate::numerics::round_f16(8.0 * 0.25 * c);
    let want = 1.510_742_2 * h0 * 0.5 * 4.0;
    assert!(yv.iter().all(|&v| (v - want).abs() < 1e-3 * want), "{} vs {want}", yv[0]);
    // RMSNorm of a constant vector is all ones.
    assert!(b.mem().bf16(out, 64).unwrap().iter().all(|&v| (v - 1.0).abs() < 1e-2));
}

#[test]
fn graphs_record_without_executing_and_replay_on_demand() {
    let mut b = ReferenceBackend::new();
    let w = bf16_weight(&mut b, 1, 2, &[1., 1.]);
    let x = bf16_buf(&mut b, &[1., 2.]);
    let y = buf(&mut b, 4);
    let a = SpkLinearArgs { w, x, y, rows: 1, epilogue: SPK_EPI_F32, ..Default::default() };
    b.begin_graph().unwrap();
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    assert!(b.write(y, &[0; 4]).is_err(), "host writes are not capturable");
    let g = b.end_graph().unwrap();
    assert_eq!(b.mem().f32s(y, 1).unwrap(), vec![0.0], "capture must not execute");
    b.run_graph(g).unwrap();
    assert_eq!(b.mem().f32s(y, 1).unwrap(), vec![3.0]);
    b.write(x, &f32_to_bf16_bytes(&[2., 2.])).unwrap();
    b.run_graph(g).unwrap();
    assert_eq!(b.mem().f32s(y, 1).unwrap(), vec![4.0], "replay reads current data behind fixed pointers");
    assert_eq!(b.launch_counts()["K03"], 2);
}

// M2: the kernel operations the drafter's program and the screened head add.

#[test]
fn k02_pair_norms_two_plain_rows_side_by_side() {
    let mut b = ReferenceBackend::new();
    // Two rows of d = 2: embeddings e, hidden vectors h, each with its own RMSNorm weight.
    let e = bf16_buf(&mut b, &[3., 4., 1., 0.]);
    let h = bf16_buf(&mut b, &[0., 2., 6., 8.]);
    let (we, wh) = (bf16_buf(&mut b, &[1., 2.]), bf16_buf(&mut b, &[0.5, 1.]));
    let out = buf(&mut b, 2 * 4 * 2);
    let a = SpkResidNormArgs {
        plain_in: e,
        update: h,
        out_a: out,
        weight_a: we,
        weight_b: wh,
        eps: 0.0,
        ops: SPK_RN_PLAIN | SPK_RN_PAIR,
        rows: 2,
        d_model: 2,
        ..Default::default()
    };
    b.launch(&KernelCall::ResidNorm(&a)).unwrap();
    // rms([3, 4]) = √12.5, rms([0, 2]) = √2, rms([1, 0]) = √0.5, rms([6, 8]) = √50.
    let r = |x: f32, ms: f32, w: f32| crate::numerics::round_bf16(x / ms.sqrt() * w);
    let want = [r(3., 12.5, 1.), r(4., 12.5, 2.), r(0., 2., 0.5), r(2., 2., 1.), r(1., 0.5, 1.), r(0., 0.5, 2.), r(6., 50., 0.5), r(8., 50., 1.)];
    assert_eq!(b.mem().bf16(out, 8).unwrap(), want);
    // PAIR is a mode of the plain norm: with the wide-residual operations it is refused.
    assert!(b.launch(&KernelCall::ResidNorm(&SpkResidNormArgs { ops: SPK_RN_PAIR | SPK_RN_READ_A, ..a })).is_err());
}

/// One K11 append of one row, returning the KV row, the indexer key, `head_w` and `x_ln` it wrote.
fn k11_append(b: &mut ReferenceBackend, at: u64, set: impl FnOnce(&mut ReferenceBackend, &mut SpkDsaIndexArgs)) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let (qh, hd, ih, idim, d) = (2usize, 32usize, 2usize, 16usize, 8usize);
    let kvb = kv_row_bytes(hd as u32) as u64;
    let (kv, ik) = (buf(b, 8 * kvb), buf(b, 8 * 20));
    let mut sv = SpkSlotView { capacity_tokens: 8, kv_layers: 1, ..Default::default() };
    (sv.kv_rows[0], sv.index_keys[0]) = (kv, ik);
    let slot = buf(b, 288);
    b.write(slot, &sv.to_bytes()).unwrap();
    let qkv = bf16_buf(b, &(0..qh * hd + 2 * hd).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect::<Vec<_>>());
    let x = bf16_buf(b, &(0..d).map(|i| i as f32 * 0.25 - 1.0).collect::<Vec<_>>());
    let wk_wp = bf16_weight(b, (idim + ih) as u32, d as u32, &(0..(idim + ih) * d).map(|i| (i % 5) as f32 * 0.125 - 0.25).collect::<Vec<_>>());
    let (head_w, x_ln) = (buf(b, ih as u64 * 4), buf(b, d as u64 * 2));
    let mut a = SpkDsaIndexArgs {
        qkv,
        x,
        wk_wp,
        head_w,
        x_ln,
        slot,
        ops: SPK_DSA_APPEND,
        rows: 1,
        q_heads: qh as u32,
        head_dim: hd as u32,
        idx_heads: ih as u32,
        idx_dim: idim as u32,
        ..Default::default()
    };
    set(b, &mut a);
    b.launch(&KernelCall::DsaIndex(&a)).unwrap();
    let m = b.mem();
    (m.read(kv + at * kvb, kvb as usize).unwrap(), m.read(ik + at * 20, 20).unwrap(), m.f32s(head_w, ih).unwrap(), m.bf16(x_ln, d).unwrap())
}

#[test]
fn k11_packed_norms_and_an_offset_from_the_control_block_address_the_same_row() {
    let (idim, d) = (16usize, 8usize);
    let qw: Vec<f32> = (0..d).map(|i| 1.0 + i as f32 * 0.125).collect();
    let qb: Vec<f32> = (0..d).map(|i| i as f32 * 0.25).collect();
    let kw: Vec<f32> = (0..idim).map(|i| 0.5 + i as f32 * 0.0625).collect();
    let kb: Vec<f32> = (0..idim).map(|i| -(i as f32) * 0.125).collect();
    // The trunk's way: weight then bias per norm, row 0 at an absolute position.
    let mut b = ReferenceBackend::new();
    let trunk = k11_append(&mut b, 5, |b, a| {
        a.q_norm = bf16_buf(b, &[qw.clone(), qb.clone()].concat());
        a.k_norm = bf16_buf(b, &[kw.clone(), kb.clone()].concat());
        a.start_position = 5;
    });
    // The drafter's way: one `[2, d + idim]` tensor, and the position as an offset from the
    // control block's (draft pass j runs at `position + j − 1`).
    let mut b = ReferenceBackend::new();
    let drafter = k11_append(&mut b, 5, |b, a| {
        let packed = bf16_buf(b, &[qw.clone(), kw.clone(), qb.clone(), kb.clone()].concat());
        (a.q_norm, a.k_norm) = (packed, packed + d as u64 * 2);
        a.ops |= SPK_DSA_PACKED_NORMS;
        a.ctl = ctl_buf(b, &SpkStepCtl { position: 3, ..Default::default() });
        (a.from_ctl, a.start_position) = (1, 2);
    });
    assert_eq!(drafter, trunk);
    assert!(trunk.0.iter().any(|&x| x != 0) && trunk.1.iter().any(|&x| x != 0));
    // The biases matter: without them the key and the indexer's query input differ.
    let mut b = ReferenceBackend::new();
    let unbiased = k11_append(&mut b, 5, |b, a| {
        a.q_norm = bf16_buf(b, &[qw.clone(), vec![0.0; d]].concat());
        a.k_norm = bf16_buf(b, &[kw.clone(), vec![0.0; idim]].concat());
        a.start_position = 5;
    });
    assert_ne!(unbiased.1, trunk.1);
    assert_ne!(unbiased.3, trunk.3);
}

#[test]
fn k01_gathers_the_commit_row_of_scratch_rows() {
    let mut b = ReferenceBackend::new();
    // Three rows of d = 4 in scratch, described as a RAW_BF16 table; the id is the commit row.
    let rows = bf16_weight(&mut b, 3, 4, &(0..12).map(|i| i as f32).collect::<Vec<_>>());
    let ctl = ctl_buf(&mut b, &SpkStepCtl { commit_row: 2, ..Default::default() });
    let out = buf(&mut b, 8);
    let a = SpkEmbedGatherArgs { ctl, ids: ctl + SpkStepCtl::COMMIT_ROW_OFFSET, table: rows, streams: 0, plain: out, rows: 1, d_model: 4 };
    b.launch(&KernelCall::EmbedGather(&a)).unwrap();
    assert_eq!(b.mem().bf16(out, 4).unwrap(), vec![8., 9., 10., 11.]);
    // A draft pass reads its token the same way, from the window the draft head wrote into.
    let mut c = read_ctl(&b, ctl);
    c.window_ids[2] = 1;
    b.write(ctl, &c.to_bytes()).unwrap();
    b.launch(&KernelCall::EmbedGather(&SpkEmbedGatherArgs { ids: ctl + SpkStepCtl::window_id_offset(2), ..a })).unwrap();
    assert_eq!(b.mem().bf16(out, 4).unwrap(), vec![4., 5., 6., 7.]);
}

#[test]
fn k13_draft_head_writes_its_draft_into_the_window() {
    let mut b = ReferenceBackend::new();
    let head = bf16_weight(&mut b, 3, 2, &[1., 0., 0., 1., 1., 1.]);
    let x = bf16_buf(&mut b, &[-1., 2.]);
    let shortlist = buf(&mut b, 12);
    b.mem_mut().put_u32(shortlist, &[100, 200, 300]).unwrap();
    let before = SpkStepCtl { position: 7, k_drafts: 2, flags_out: CTL_STOP_HIT, ..Default::default() };
    let ctl = ctl_buf(&mut b, &before);
    // No logits buffer and no control block: only the draft is written, at `window_ids[2]`.
    let a = SpkHeadArgs {
        head,
        x,
        shortlist,
        argmax_out: ctl + SpkStepCtl::window_id_offset(2),
        ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX,
        rows: 1,
        ..Default::default()
    };
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!(c.window_ids, [0, 0, 200, 0, 0, 0, 0, 0]);
    assert_eq!((c.position, c.k_drafts, c.flags_out), (7, 2, CTL_STOP_HIT));
    // Logits that are not numbers are no fault of the step: the draft is whatever the argmax is.
    let nan = bf16_buf(&mut b, &[f32::NAN, 1.0]);
    b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { x: nan, ..a })).unwrap();
    assert_eq!(read_ctl(&b, ctl).flags_out & CTL_NUMERIC_FAULT, 0);
}

/// A Q2 screen whose approximate row `r` is the constant `offsets[r]` (codes 0, so every weight
/// is its row's offset): V = 16, d = 64.
fn q2_constant_rows(b: &mut ReferenceBackend, offsets: &[f32; 16]) -> (SpkWeight, SpkWeight) {
    let codes = buf(b, 64 * 4);
    let mut params = vec![];
    for &o in offsets {
        params.extend(f32_to_f16_bytes(&[0.0, o]));
    }
    let p = buf(b, params.len() as u64);
    b.write(p, &params).unwrap();
    (SpkWeight { dev: codes, bytes: 256, ..Default::default() }, SpkWeight { dev: p, bytes: params.len() as u64, ..Default::default() })
}

#[test]
fn k13_screen_keeps_the_margin_rescores_exactly_and_flags_an_overflow_per_step() {
    let mut b = ReferenceBackend::new();
    // x sums to 1, so the approximate logit of row r is its offset: 0, −1, …, −15.
    let x = bf16_buf(&mut b, &[1.0 / 64.0; 64]);
    let offsets: [f32; 16] = std::array::from_fn(|r| -(r as f32));
    let (q2_codes, q2_params) = q2_constant_rows(&mut b, &offsets);
    // The exact head disagrees with the screen about the order: row r scores r.
    let exact: Vec<f32> = (0..16).flat_map(|r| vec![r as f32; 64]).collect();
    let head = bf16_weight(&mut b, 16, 64, &exact);
    let (cand_ids, cand_logits, logits) = (buf(&mut b, 8 * 4), buf(&mut b, 8 * 4), buf(&mut b, 16 * 4));
    let ctl = ctl_buf(&mut b, &SpkStepCtl { flags_out: CTL_SCREEN_OVERFLOW, ..Default::default() });
    let a = SpkHeadArgs {
        head,
        q2_codes,
        q2_params,
        x,
        cand_ids,
        cand_logits,
        ctl,
        margin: 2.5,
        ops: SPK_HEAD_SCREEN | SPK_HEAD_RESCORE,
        rows: 1,
        cap: 4,
        ..Default::default()
    };
    b.launch(&KernelCall::HeadScreen(&a)).unwrap();
    // Within 2.5 of the best approximate logit: rows 0, 1, 2, with their exact logits. The flag an
    // earlier step left is cleared.
    let c = read_ctl(&b, ctl);
    assert_eq!((c.cand_count[0], c.flags_out & CTL_SCREEN_OVERFLOW), (3, 0));
    assert_eq!(b.mem().u32s(cand_ids, 3).unwrap(), vec![0, 1, 2]);
    assert_eq!(b.mem().f32s(cand_logits, 3).unwrap(), vec![0., 1., 2.]);
    // K14 samples from the candidates: the best exact logit among them — not the full head's
    // argmax (row 15), which this too-narrow margin screened out.
    let sampled = buf(&mut b, 4);
    let s = SpkSampleArgs {
        ctl,
        cand_ids,
        cand_logits,
        logits,
        sampled,
        ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
        rows: 1,
        cap: 4,
        vocab: 16,
        ring_entries: 4,
        ..Default::default()
    };
    b.launch(&KernelCall::SampleVerify(&s)).unwrap();
    assert_eq!(read_ctl(&b, ctl).emit_ids[0], 2);
    // `min_rank` keeps candidates whatever the margin; more than the cap is an overflow, which
    // K14's verification leaves for the host to see.
    b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { min_rank: 6, ..a })).unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!((c.cand_count[0], c.flags_out & CTL_SCREEN_OVERFLOW), (4, CTL_SCREEN_OVERFLOW));
    b.launch(&KernelCall::SampleVerify(&s)).unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!((c.emit_ids[0], c.flags_out & CTL_SCREEN_OVERFLOW), (3, CTL_SCREEN_OVERFLOW));
    // The audit's head: the full logits next to the candidates, in one launch.
    b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { logits, ops: SPK_HEAD_FULL | SPK_HEAD_SCREEN | SPK_HEAD_RESCORE, ..a })).unwrap();
    assert_eq!(b.mem().f32s(logits, 16).unwrap(), (0..16).map(|r| r as f32).collect::<Vec<_>>());
    assert_eq!(read_ctl(&b, ctl).flags_out & CTL_SCREEN_OVERFLOW, 0);
}

#[test]
fn k14_samples_a_window_then_verifies_it_in_a_later_launch() {
    let mut b = ReferenceBackend::new();
    // Three rows over a vocabulary of 4: argmax 1, 3, 0.
    let logits = f32_buf(&mut b, &[0., 5., 1., 2., 0., 1., 2., 9., 7., 1., 2., 3.]);
    let sampled = buf(&mut b, 12);
    let mut before = SpkStepCtl { position: 20, context_len: 20, ring_base: 3, rows: 3, k_drafts: 2, ..Default::default() };
    before.window_ids = [6, 1, 2, 0, 0, 0, 0, 0];
    let ctl = ctl_buf(&mut b, &before);
    let a = SpkSampleArgs { ctl, logits, sampled, ops: SPK_SV_SAMPLE, rows: 3, vocab: 4, ring_entries: 4, ..Default::default() };
    b.launch(&KernelCall::SampleVerify(&a)).unwrap();
    // Sampling writes the tokens and leaves the control block as it was: the drafter's window
    // pass still finds the window's position.
    assert_eq!(b.mem().u32s(sampled, 3).unwrap(), vec![1, 3, 0]);
    assert_eq!(read_ctl(&b, ctl).to_bytes(), before.to_bytes());
    // Verification: draft 1 was right, draft 2 (2 ≠ 3) was not — two tokens, commit row 1.
    b.launch(&KernelCall::SampleVerify(&SpkSampleArgs { ops: SPK_SV_VERIFY, ..a })).unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!((c.n_acc, c.n_emit, c.commit_row, &c.emit_ids[..2]), (1, 2, 1, &[1u32, 3][..]));
    assert_eq!((c.position, c.context_len, c.ring_base, c.prev_position, c.prev_ring_base), (22, 22, 1, 20, 3));
    assert_eq!(c.window_ids[0], 3, "the next window starts from the last emitted token");
    // The host sampler's path: its tokens, the same verification.
    b.write(ctl, &before.to_bytes()).unwrap();
    b.mem_mut().put_u32(sampled, &[1, 2, 2]).unwrap();
    b.launch(&KernelCall::SampleVerify(&SpkSampleArgs { ops: SPK_SV_VERIFY, ..a })).unwrap();
    let c = read_ctl(&b, ctl);
    assert_eq!((c.n_acc, c.n_emit, c.position, c.ring_base, &c.emit_ids[..3]), (2, 3, 23, 2, &[1u32, 2, 2][..]));
    // A window and its drafts have to agree.
    assert!(b.launch(&KernelCall::SampleVerify(&SpkSampleArgs { ops: SPK_SV_VERIFY, rows: 2, ..a })).is_err());
}

#[test]
fn k03_swiglu_epilogue_multiplies_the_projection_by_the_silu_of_the_gate() {
    let mut b = ReferenceBackend::new();
    // W = [[1, 0], [0, 2]], x = [1.5, -0.5] → W·x = [1.5, -1]; gate g = [2, -1].
    let w = bf16_weight(&mut b, 2, 2, &[1., 0., 0., 2.]);
    let x = bf16_buf(&mut b, &[1.5, -0.5]);
    let gate = bf16_buf(&mut b, &[2., -1.]);
    let y = buf(&mut b, 4);
    let a = SpkLinearArgs { w, x, y, add: gate, epilogue: SPK_EPI_SWIGLU_BF16, rows: 1, ksplit: 1, ..Default::default() };
    b.launch(&KernelCall::LinearDecode(&a)).unwrap();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    // Gate 2 with up 1.5; gate −1 with up −1.
    let want = [crate::numerics::round_bf16(silu(2.0) * 1.5), crate::numerics::round_bf16(-silu(-1.0))];
    assert_eq!(b.mem().bf16(y, 2).unwrap(), want);
}

/// A slot of `capacity` positions with one packed dense KV arena, and its record.
fn gqa_slot(b: &mut ReferenceBackend, capacity: u64, row_bytes: u32) -> (Dev, Dev) {
    let kv = buf(b, capacity * row_bytes as u64);
    let mut sv = SpkSlotView { capacity_tokens: capacity, kv_layers: 1, ring_entries: 1, ..Default::default() };
    sv.kv_rows[0] = kv;
    let slot = buf(b, SpkSlotView::BYTES as u64);
    b.write(slot, &sv.to_bytes()).unwrap();
    (kv, slot)
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn k15_rotates_q_and_k_by_position_and_appends_k_and_v_to_its_layer() {
    let mut b = ReferenceBackend::new();
    let (layers, hq, hkv, hd) = (2u32, 2usize, 1usize, 4usize);
    let rb = gqa_kv_row_bytes(layers, hkv as u32, hd as u32);
    let (kv, slot) = gqa_slot(&mut b, 8, rb);
    let row: Vec<f32> = (0..(hq + 2 * hkv) * hd).map(|i| (i as f32 - 6.0) * 0.25).collect();
    let qkv = bf16_buf(&mut b, &row);
    let inv_freq = f32_buf(&mut b, &[1.0, 0.01]);
    let a = SpkGqaKvArgs {
        qkv,
        inv_freq,
        slot,
        start_position: 3,
        ops: SPK_GQA_ROPE_APPEND,
        rows: 1,
        layer: 1,
        layers,
        q_heads: hq as u32,
        kv_heads: hkv as u32,
        head_dim: hd as u32,
        ..Default::default()
    };
    b.launch_dense(&DenseCall::GqaKv(&a)).unwrap();
    // Rotate-half by hand: pair (i, i + 2), θ = 3 · inv_freq[i].
    let rot = |x: &[f32]| {
        let mut o = x.to_vec();
        for (i, f) in [1.0f32, 0.01].iter().enumerate() {
            let (s, c) = ((3.0 * f) as f64).sin_cos();
            o[i] = x[i] * c as f32 - x[i + 2] * s as f32;
            o[i + 2] = x[i + 2] * c as f32 + x[i] * s as f32;
        }
        o
    };
    let round = |v: Vec<f32>| v.into_iter().map(crate::numerics::round_bf16).collect::<Vec<_>>();
    let q_want = round([rot(&row[0..4]), rot(&row[4..8])].concat());
    assert_eq!(b.mem().bf16(qkv, 8).unwrap(), q_want, "the queries are rotated in place");
    let stored = b.mem().bf16(kv + 3 * rb as u64, (rb / 2) as usize).unwrap();
    assert!(stored[..8].iter().all(|&v| v == 0.0), "layer 0 of the row is untouched");
    assert_eq!(&stored[8..12], &round(rot(&row[8..12]))[..], "layer 1's K, rotated");
    assert_eq!(&stored[12..16], &row[12..16], "layer 1's V, as projected");
    assert!(b.mem().bf16(kv + 2 * rb as u64, 16).unwrap().iter().all(|&v| v == 0.0), "only position 3 is written");
    assert_eq!(b.launch_counts().get("K15"), Some(&1));
    // A window beyond the slot's capacity is refused.
    assert!(b.launch_dense(&DenseCall::GqaKv(&SpkGqaKvArgs { start_position: 8, ..a })).is_err());
}

/// Causal GQA by the textbook, in f64, over K and V as stored.
#[allow(clippy::too_many_arguments)]
fn naive_gqa(q: &[f32], keys: &[Vec<f32>], visible: &[usize], hq: usize, hkv: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; hq * hd];
    for h in 0..hq {
        let g = h / (hq / hkv);
        let sc: Vec<f64> =
            visible.iter().map(|&p| (0..hd).map(|c| q[h * hd + c] as f64 * keys[p][g * hd + c] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = sc.iter().map(|s| (s - mx).exp()).sum();
        for c in 0..hd {
            let v: f64 = visible.iter().zip(&sc).map(|(&p, s)| (s - mx).exp() / z * keys[p][(hkv + g) * hd + c] as f64).sum();
            out[h * hd + c] = v as f32;
        }
    }
    out
}

#[test]
fn k16_matches_textbook_causal_gqa_over_the_context_and_the_window() {
    let mut b = ReferenceBackend::new();
    let (layers, layer, hq, hkv, hd) = (3u32, 2u32, 4usize, 2usize, 8usize);
    let rb = gqa_kv_row_bytes(layers, hkv as u32, hd as u32);
    let (kv, slot) = gqa_slot(&mut b, 16, rb);
    let (base, rows) = (5usize, 3usize);
    let mut seed = 7u64;
    // Layer 2's K and V of positions [0, base + rows), as K15 would have left them.
    let off = layer as u64 * 4 * (hkv * hd) as u64;
    let mut keys = vec![];
    for p in 0..base + rows {
        let kvv: Vec<f32> = (0..2 * hkv * hd).map(|_| crate::numerics::round_bf16(lcg(&mut seed))).collect();
        b.write(kv + p as u64 * rb as u64 + off, &f32_to_bf16_bytes(&kvv)).unwrap();
        keys.push(kvv);
    }
    let width = (hq + 2 * hkv) * hd;
    let qrows: Vec<f32> = (0..rows * width).map(|_| crate::numerics::round_bf16(lcg(&mut seed))).collect();
    let qkv = bf16_buf(&mut b, &qrows);
    let out = buf(&mut b, (rows * hq * hd * 2) as u64);
    let mut c = SpkStepCtl { position: base as u64, ..Default::default() };
    c.rows = rows as u32;
    let ctl = ctl_buf(&mut b, &c);
    let a = SpkGqaAttendArgs {
        qkv,
        out,
        ctl,
        slot,
        rows: rows as u32,
        from_ctl: 1,
        layer,
        layers,
        q_heads: hq as u32,
        kv_heads: hkv as u32,
        head_dim: hd as u32,
        ..Default::default()
    };
    b.launch_dense(&DenseCall::GqaAttend(&a)).unwrap();
    let got = b.mem().bf16(out, rows * hq * hd).unwrap();
    for r in 0..rows {
        let visible: Vec<usize> = (0..=base + r).collect();
        let want = naive_gqa(&qrows[r * width..], &keys, &visible, hq, hkv, hd);
        for (i, (g, w)) in got[r * hq * hd..(r + 1) * hq * hd].iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-2 * w.abs().max(0.1), "row {r} value {i}: {g} vs {w}");
        }
    }
    // The same launch at an absolute position gives the same rows.
    let out2 = buf(&mut b, (rows * hq * hd * 2) as u64);
    b.launch_dense(&DenseCall::GqaAttend(&SpkGqaAttendArgs { out: out2, ctl: 0, from_ctl: 0, start_position: base as u64, ..a })).unwrap();
    assert_eq!(b.mem().bf16(out2, rows * hq * hd).unwrap(), got);
}

#[test]
fn k16_tree_rows_see_their_ancestors_only_and_k15_moves_the_accepted_path() {
    let mut b = ReferenceBackend::new();
    let (layers, hq, hkv, hd) = (1u32, 2usize, 1usize, 4usize);
    let rb = gqa_kv_row_bytes(layers, hkv as u32, hd as u32);
    let width = (hq + 2 * hkv) * hd;
    let mut seed = 11u64;
    let base = 2u64;
    // Rows: 0 the root, 1 and 2 two candidates for the first draft, 3 a child of 2.
    let tree_parents = [SPK_TREE_ROOT, 0, 0, 2];
    let qrows: Vec<f32> = (0..4 * width).map(|_| crate::numerics::round_bf16(lcg(&mut seed))).collect();
    let committed: Vec<f32> = (0..2 * width).map(|_| crate::numerics::round_bf16(lcg(&mut seed))).collect();
    let inv_freq_v = [0.5f32, 0.05];
    let geometry = |rows: u32, qkv: Dev, tree: Dev, slot: Dev, inv_freq: Dev| SpkGqaKvArgs {
        qkv,
        inv_freq,
        tree,
        slot,
        start_position: base,
        ops: SPK_GQA_ROPE_APPEND,
        rows,
        layer: 0,
        layers,
        q_heads: hq as u32,
        kv_heads: hkv as u32,
        head_dim: hd as u32,
        ..Default::default()
    };
    let inv_freq = f32_buf(&mut b, &inv_freq_v);
    // The tree window.
    let (kv_t, slot_t) = gqa_slot(&mut b, 8, rb);
    let pre = bf16_buf(&mut b, &committed);
    b.launch_dense(&DenseCall::GqaKv(&SpkGqaKvArgs { start_position: 0, ..geometry(2, pre, 0, slot_t, inv_freq) })).unwrap();
    let qkv_t = bf16_buf(&mut b, &qrows);
    let tree = buf(&mut b, 16);
    b.mem_mut().put_u32(tree, &tree_parents).unwrap();
    b.launch_dense(&DenseCall::GqaKv(&geometry(4, qkv_t, tree, slot_t, inv_freq))).unwrap();
    let out_t = buf(&mut b, (4 * hq * hd * 2) as u64);
    let attend = |qkv: Dev, out: Dev, tree: Dev, slot: Dev, rows: u32| SpkGqaAttendArgs {
        qkv,
        out,
        tree,
        slot,
        start_position: base,
        rows,
        layer: 0,
        layers,
        q_heads: hq as u32,
        kv_heads: hkv as u32,
        head_dim: hd as u32,
        ..Default::default()
    };
    b.launch_dense(&DenseCall::GqaAttend(&attend(qkv_t, out_t, tree, slot_t, 4))).unwrap();
    // The path 0 → 2 → 3 as a chain of three rows in a fresh slot gives the same rows bit for bit:
    // the same positions (depths 0, 1, 2), the same visible keys.
    let (kv_c, slot_c) = gqa_slot(&mut b, 8, rb);
    let pre = bf16_buf(&mut b, &committed);
    b.launch_dense(&DenseCall::GqaKv(&SpkGqaKvArgs { start_position: 0, ..geometry(2, pre, 0, slot_c, inv_freq) })).unwrap();
    let path: Vec<f32> = [0usize, 2, 3].iter().flat_map(|&r| qrows[r * width..(r + 1) * width].to_vec()).collect();
    let qkv_c = bf16_buf(&mut b, &path);
    b.launch_dense(&DenseCall::GqaKv(&geometry(3, qkv_c, 0, slot_c, inv_freq))).unwrap();
    let out_c = buf(&mut b, (3 * hq * hd * 2) as u64);
    b.launch_dense(&DenseCall::GqaAttend(&attend(qkv_c, out_c, 0, slot_c, 3))).unwrap();
    let (t, c) = (b.mem().bf16(out_t, 4 * hq * hd).unwrap(), b.mem().bf16(out_c, 3 * hq * hd).unwrap());
    let n = hq * hd;
    assert_eq!(&t[..n], &c[..n], "the root");
    assert_eq!(&t[2 * n..3 * n], &c[n..2 * n], "row 2 does not see its sibling, row 1");
    assert_eq!(&t[3 * n..4 * n], &c[2 * n..3 * n], "row 3 sees rows 0 and 2");
    // Committing the path: rows 2 and 3 move to 1 and 2; the arena is then the chain's.
    let moves = buf(&mut b, 16);
    b.mem_mut().put_u32(moves, &[2, 1, 3, 2]).unwrap();
    let mv = SpkGqaKvArgs { ops: SPK_GQA_KV_MOVE, moves, n_moves: 2, ..geometry(4, qkv_t, tree, slot_t, inv_freq) };
    b.launch_dense(&DenseCall::GqaKv(&mv)).unwrap();
    let span = (base + 3) as usize * rb as usize;
    assert_eq!(b.mem().read(kv_t, span).unwrap(), b.mem().read(kv_c, span).unwrap());
    // A tree whose parent comes after its child is refused.
    b.mem_mut().put_u32(tree, &[SPK_TREE_ROOT, 2, 0, 2]).unwrap();
    assert!(b.launch_dense(&DenseCall::GqaAttend(&attend(qkv_t, out_t, tree, slot_t, 4))).is_err());
}

#[test]
fn dense_calls_are_recorded_into_graphs_and_replayed() {
    let mut b = ReferenceBackend::new();
    let (layers, hkv, hd) = (1u32, 1usize, 2usize);
    let rb = gqa_kv_row_bytes(layers, hkv as u32, hd as u32);
    let (kv, slot) = gqa_slot(&mut b, 4, rb);
    let qkv = bf16_buf(&mut b, &[1., 0., 0.5, 0.25, 2., 3.]);
    let inv_freq = f32_buf(&mut b, &[0.0]);
    let a = SpkGqaKvArgs { qkv, inv_freq, slot, ops: SPK_GQA_ROPE_APPEND, rows: 1, layers, q_heads: 1, kv_heads: 1, head_dim: hd as u32, ..Default::default() };
    b.begin_graph().unwrap();
    b.launch_dense(&DenseCall::GqaKv(&a)).unwrap();
    let g = b.end_graph().unwrap();
    assert!(b.mem().bf16(kv, 4).unwrap().iter().all(|&v| v == 0.0), "captured, not run");
    b.run_graph(g).unwrap();
    // θ = 0: no rotation; K = [0.5, 0.25], V = [2, 3].
    assert_eq!(b.mem().bf16(kv, 4).unwrap(), vec![0.5, 0.25, 2., 3.]);
    assert_eq!(b.launch_counts().get("K15"), Some(&1));
    assert!(b.has_dense_kernels());
}

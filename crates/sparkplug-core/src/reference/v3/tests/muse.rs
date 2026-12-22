//! The operations of [`crate::backend_v3::muse`]. The drafter they make together is held to the code
//! it was released with in `sparkplug-models`, `tests/dflash.rs`.
use super::*;
use crate::layouts::packed_int4 as int4;
use crate::numerics::f32_to_f16;

/// A packed matrix in tiles, with other codes in each, and scales and offsets of the size a release has.
fn packed(r: &mut Rig, n: u32, k: u32) -> SpkWeight {
    let (stride, [_, scales, offsets, _]) = (int4::tile_stride(k as u64) as usize, int4::tile_sub_offsets(k as u64).map(|o| o as usize));
    let mut bytes = vec![0u8; n as usize / 16 * stride];
    for (t, tile) in bytes.chunks_exact_mut(stride).enumerate() {
        tile[..scales].iter_mut().enumerate().for_each(|(i, b)| *b = ((i + t * 77) * 151 % 253) as u8);
        for i in 0..k as usize / 256 * 16 {
            tile[scales + 2 * i..][..2].copy_from_slice(&f32_to_f16(0.01 + i as f32 * 1e-4).to_le_bytes());
            tile[offsets + 2 * i..][..2].copy_from_slice(&f32_to_f16(-7.6 + i as f32 * 0.01).to_le_bytes());
        }
    }
    SpkWeight {
        dev: r.bytes(&bytes),
        bytes: bytes.len() as u64,
        format: TensorFormat::PackedInt4G256 as u32,
        n,
        k,
        stride_bytes: stride as u64,
        tile_rows: 16,
        ..Default::default()
    }
}

/// A table of packed rows: the codes of row `t` begin with `t`, and each row says its own factor.
fn table(r: &mut Rig, vocab: u32, d: u32) -> SpkWeight {
    let (stride, [_, scales, offsets, factor]) = (int4::row_stride(d as u64) as usize, int4::row_sub_offsets(d as u64).map(|o| o as usize));
    let mut bytes = vec![0u8; vocab as usize * stride];
    for (t, row) in bytes.chunks_exact_mut(stride).enumerate() {
        row[..scales].iter_mut().enumerate().for_each(|(i, b)| *b = (i * 151 + t) as u8);
        for run in 0..d as usize / 256 {
            row[scales + 2 * run..][..2].copy_from_slice(&f32_to_f16(0.5 + run as f32).to_le_bytes());
            row[offsets + 2 * run..][..2].copy_from_slice(&f32_to_f16(-7.0 - t as f32).to_le_bytes());
        }
        row[factor..][..4].copy_from_slice(&(0.25 + t as f32).to_le_bytes());
    }
    SpkWeight {
        dev: r.bytes(&bytes),
        bytes: bytes.len() as u64,
        format: TensorFormat::PackedInt4G256 as u32,
        n: vocab,
        k: d,
        stride_bytes: stride as u64,
        tile_rows: 1,
        ..Default::default()
    }
}

/// K03 with each of its epilogues, `linear` with a gate, and K13 cannot tell a packed matrix from the
/// BF16 matrix it stands for. This is what "the release's codes, unchanged" means to a kernel.
#[test]
fn a_packed_matrix_is_the_bf16_matrix_it_stands_for() {
    const ROWS: u32 = 3;
    let (n, k) = (32, 512);
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let w = packed(&mut r, n, k);
    let codes = r.read(w.dev, w.bytes as usize);
    let weights = int4::decode(&codes, n as usize, k as usize);
    assert!(weights.iter().any(|w| *w > 0.0) && weights.iter().any(|w| *w < 0.0));
    let bf16 = r.matrix(n, k, &weights);
    let (x, add) = (r.rows(&noise((ROWS * k) as usize, 2)), r.rows(&noise((ROWS * n) as usize, 3)));
    let (y, want) = (r.room((ROWS * n) as usize), r.room((ROWS * n) as usize));
    let bytes = 4 * (ROWS * n) as usize;
    for epilogue in [SPK_EPI_NONE, SPK_EPI_ADD_BF16, SPK_EPI_SWIGLU_BF16, SPK_EPI_HALF, SPK_EPI_F32] {
        for (w, y) in [(w, y), (bf16, want)] {
            let k03 = SpkLinearArgs { w, x, y, add, epilogue, rows: ROWS, ksplit: 1, ..Default::default() };
            r.b.launch(&KernelCall::LinearDecode(&k03)).unwrap();
        }
        let (got, plain) = (r.read(y, bytes), r.read(want, bytes));
        assert!(got == plain && got.iter().any(|b| *b != 0), "epilogue {epilogue}");
    }
    for (w, y) in [(w, y), (bf16, want)] {
        r.run(V3Call::Linear(&SpkLinearV3Args { w, x, y, add, epilogue: SPK_V3_EPI_GATE, rows: ROWS, elem: r.e as u32, ..Default::default() }));
    }
    assert_eq!(r.read(y, bytes), r.read(want, bytes));
    for (head, logits) in [(w, y), (bf16, want)] {
        r.b.launch(&KernelCall::HeadScreen(&SpkHeadArgs { head, x, logits, ctl: r.ctl, ops: SPK_HEAD_FULL, rows: ROWS, ..Default::default() })).unwrap();
    }
    let (got, plain) = (r.read(y, bytes), r.read(want, bytes));
    assert!(got == plain && got != vec![0; bytes]);
}

/// A row of the table by itself, times the factor it ends with, and the token that fills a block.
#[test]
fn a_packed_table_is_looked_up_by_the_row() {
    let d = 512usize;
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let table = table(&mut r, 5, d as u32);
    // (code + offset) · scale, by the formula: `code` alternates between the halves of a byte.
    let row = |t: usize, factor: f32| -> Vec<f32> {
        let byte = |c: usize| ((c / 2) * 151 + t) as u8;
        let code = |c: usize| if c % 2 == 0 { byte(c) & 0xF } else { byte(c) >> 4 };
        (0..d).map(|c| round_bf16(round_bf16((code(c) as f32 - 7.0 - t as f32) * [0.5, 1.5][c / 256]) * factor)).collect()
    };
    let (ids, streams) = (r.u32s(&[4, 0, 3]), r.room(6 * d));
    let a = SpkEmbedPackedArgs { table, ids, streams, rows: 3, branches: 2, ..Default::default() };
    r.run(V3Call::EmbedPacked(&a));
    assert_eq!(r.get(streams, 6 * d), [row(4, 1.0), row(4, 1.0), row(0, 1.0), row(0, 1.0), row(3, 1.0), row(3, 1.0)].concat());
    r.run(V3Call::EmbedPacked(&SpkEmbedPackedArgs { branches: 1, normed: 1, ..a }));
    assert_eq!(r.get(streams, 3 * d), [row(4, 4.25), row(0, 0.25), row(3, 3.25)].concat());

    // A block: the last token of the window, then the mask. `ids` ends before the rows that are filled.
    r.b.write(r.ctl, &SpkStepCtl { window_ids: [1, 9, 9, 9, 9, 9, 9, 9], ..Default::default() }.to_bytes()).unwrap();
    let ctl = r.ctl;
    let block = SpkEmbedPackedArgs { ids: 0, ctl, branches: 1, fill_from: 1, fill: 2, ..a };
    r.run(V3Call::EmbedPacked(&block));
    assert_eq!(r.get(streams, 3 * d), [row(1, 1.0), row(2, 1.0), row(2, 1.0)].concat());

    let refuse = |r: &mut Rig, a: SpkEmbedPackedArgs, why: &str| {
        let said = r.launch(V3Call::EmbedPacked(&a)).unwrap_err().to_string();
        assert!(said.contains(why), "expected `{why}`: {said}");
    };
    refuse(&mut r, SpkEmbedPackedArgs { fill: 5, ..block }, "token 5 in a table of 5");
    refuse(&mut r, SpkEmbedPackedArgs { fill_from: 0, ..block }, "token 9 in a table of 5");
    refuse(&mut r, SpkEmbedPackedArgs { rows: 9, fill_from: 0, ..block }, "the step control block holds 8");
    refuse(&mut r, SpkEmbedPackedArgs { table: SpkWeight { tile_rows: 16, ..table }, ..a }, "is no packed INT4 table");
    let bf16 = SpkWeight { format: TensorFormat::RawBf16 as u32, ..table };
    refuse(&mut r, SpkEmbedPackedArgs { table: bf16, ..a }, "is no packed INT4 table");
}

/// K02 with the weights of a release. Where every factor is a BF16 number as well, it is K02 to the bit, and
/// where they are not, it multiplies by what K02 would have to round.
#[test]
fn a_norm_takes_weights_around_zero_as_they_are() {
    let (rows, d) = (3usize, 64usize);
    let run = |w: &[f32], centered: bool, ops: u32| {
        let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
        let a = SpkResidNormArgs {
            streams: r.rows(&noise(rows * 3 * d, 1)),
            update: r.rows(&noise(rows * d, 2)),
            plain_in: r.rows(&noise(rows * d, 3)),
            out_a: r.room(rows * d),
            write_gain: [1.0, 0.5, 0.0],
            retain: [1.0, 0.25, 0.0],
            read_a: [1.0, -0.5, 0.25],
            weight_a: r.bf16s(w),
            eps: 1e-5,
            ops,
            rows: rows as u32,
            d_model: d as u32,
            ..Default::default()
        };
        if centered {
            r.run(V3Call::CenteredNorm(&a));
        } else {
            r.b.launch(&KernelCall::ResidNorm(&a)).unwrap();
        }
        (r.get(a.out_a, rows * d), r.get(a.streams, rows * 3 * d))
    };
    let factors = |w: &[f32]| w.iter().map(|w| 1.0 + w).collect::<Vec<f32>>();
    // Steps of 2⁻⁷, from −0.5 on.
    let exact: Vec<f32> = (0..d).map(|i| i as f32 / 128.0 - 0.5).collect();
    let fine: Vec<f32> = exact.iter().map(|w| round_bf16(w + 0.0031)).collect();
    for ops in [SPK_RN_PLAIN, SPK_RN_READ_A, SPK_RN_READ_A | SPK_RN_WRITE] {
        assert!(run(&exact, true, ops) == run(&factors(&exact), false, ops), "ops {ops}");
        let ((got, _), (rounded, _)) = (run(&fine, true, ops), run(&factors(&fine), false, ops));
        assert!(got != rounded, "ops {ops}: the factors were rounded");
    }
    // By the formula, for a plain row.
    let (got, _) = run(&fine, true, SPK_RN_PLAIN);
    for (x, got) in noise(rows * d, 3).chunks(d).zip(got.chunks(d)) {
        let x: Vec<f32> = x.iter().map(|x| round_bf16(*x)).collect();
        let r = 1.0 / (x.iter().map(|x| x * x).sum::<f32>() / d as f32 + 1e-5).sqrt();
        assert_eq!(got, x.iter().zip(&fine).map(|(x, w)| round_bf16(x * r * (1.0 + w))).collect::<Vec<_>>());
    }

    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    for ops in [0, SPK_RN_WRITE, SPK_RN_READ_B, SPK_RN_READ_A | SPK_RN_READ_B, SPK_RN_PLAIN | SPK_RN_PAIR, SPK_RN_PLAIN | SPK_RN_WRITE] {
        let said = r.launch(V3Call::CenteredNorm(&SpkResidNormArgs { ops, ..Default::default() })).unwrap_err().to_string();
        assert!(said.contains("it has one weight"), "ops {ops}: {said}");
    }
}

/// A row of a block sees what the last row of a chain sees that ends where the block ends and looks
/// back as many positions more as the row stands before that end.
#[test]
fn a_block_attends_to_all_of_itself() {
    const ROWS: usize = 5;
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let mut r = Rig::new(Elem::Bf16, row, 8, 8);
    r.b.write(r.view.kv_rows[0], &f32_to_bf16_bytes(&noise((64 * row / 2) as usize, 1))).unwrap();
    let queries = noise(ROWS * WIDTH, 2);
    let (q, out, one) = (r.rows(&queries), r.room(ROWS * HQ * HD), r.room(HQ * HD));
    let (hq, hkv, hd, stride) = (HQ as u32, HKV as u32, HD as u32, WIDTH as u32);
    let bytes = 2 * HQ * HD;
    for (base, window) in [(20u64, 0u32), (0, 0), (20, 8), (20, 2), (3, 8), (0, 1)] {
        let at = r.pass(base, ROWS as u32);
        let block = SpkAttendBlockArgs { at, q, out, stride, window, layer: 1, layers: LAYERS, q_heads: hq, kv_heads: hkv, head_dim: hd, reserved: 0 };
        r.run(V3Call::AttendBlock(&block));
        for i in 0..ROWS {
            let after = (ROWS - 1 - i) as u32;
            let chain = SpkAttendV3Args {
                at: r.pass(base + ROWS as u64 - 1, 1),
                q: q + (i * 2 * WIDTH) as u64,
                out: one,
                stride,
                window: if window == 0 { 0 } else { window + after },
                layer: 1,
                layers: LAYERS,
                q_heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                elem: r.e as u32,
                ..Default::default()
            };
            r.run(V3Call::Attend(&chain));
            let (got, want) = (r.read(out + (i * bytes) as u64, bytes), r.read(one, bytes));
            assert_eq!(got, want, "base {base}, window {window}, row {i}");
        }
    }
    let at = r.pass(0, 1);
    let block = SpkAttendBlockArgs { at, q, out, stride, layers: LAYERS, q_heads: hq, kv_heads: hkv, head_dim: hd, ..Default::default() };
    for (a, why) in [
        (SpkAttendBlockArgs { q_heads: 3, kv_heads: 2, ..block }, "3 q heads over 2 KV heads"),
        (SpkAttendBlockArgs { stride: hq * hd - 1, ..block }, "in rows of"),
        (SpkAttendBlockArgs { layer: LAYERS, ..block }, "KV layer"),
    ] {
        let said = r.launch(V3Call::AttendBlock(&a)).unwrap_err().to_string();
        assert!(said.contains(why), "expected `{why}`: {said}");
    }
}

/// Rows of four into rows of five, the tap of a layer into the row of all taps.
#[test]
fn rows_are_copied_and_their_neighbours_are_not() {
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let (src, dst) = (r.bf16s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]), r.bf16s(&[-1.0; 10]));
    let a = SpkCopyRowsArgs { src, dst: dst + 2 * 2, rows: 2, width: 3, src_stride: 4, dst_stride: 5 };
    r.run(V3Call::CopyRows(&SpkCopyRowsArgs { rows: 1, ..a }));
    assert_eq!(r.get(dst, 10), [-1.0, -1.0, 1.0, 2.0, 3.0, -1.0, -1.0, -1.0, -1.0, -1.0]);
    r.run(V3Call::CopyRows(&SpkCopyRowsArgs { dst, ..a }));
    assert_eq!(r.get(dst, 10), [1.0, 2.0, 3.0, 2.0, 3.0, 5.0, 6.0, 7.0, -1.0, -1.0]);
    let said = r.launch(V3Call::CopyRows(&SpkCopyRowsArgs { width: 5, ..a })).unwrap_err().to_string();
    assert!(said.contains("5 elements of rows of 4, into rows of 5"), "{said}");
}

/// Two taps over three rows of four elements, in two groups of two.
#[test]
fn a_grouped_convolution_by_hand() {
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let x = r.bf16s(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 5.0, 6.0, 7.0, 8.0]);
    let base = r.bf16s(&[1.0, 1.0, 1.0, 2.0, 0.5, 0.0, 0.0, -1.0]);
    // A row's own kernel is `[tap][group]`; a fifth column belongs to somebody else.
    let dynamic = r.bf16s(&[0.0, 1.0, 9.0, 9.0, 7.0, -1.0, 0.0, 2.0, 1.0, 7.0, 0.0, 0.0, 0.0, 0.25, 7.0]);
    let out = r.bf16s(&[0.0; 12]);
    let a = SpkGroupedConvArgs { x, dynamic, base, out, rows: 3, taps: 2, d_model: 4, groups: 2, dyn_stride: 5, ..Default::default() };
    r.run(V3Call::GroupedConv(&a));
    let want = [
        // Before the first row there is nothing: `base[0]·x + dyn[0]·x`.
        [1.0, 2.0, 3.0 + 3.0, 8.0 + 4.0],
        // `(1 − 1)·x`, then `(0.5 + 2)` and `(0 + 2)` times the row before; `1·x`, `2·x`, and `1` and `0` times it.
        [2.5, 4.0, 30.0 + 3.0, 80.0 - 4.0 + 4.0],
        [5.0 + 5.0, 6.0, 7.0 + 0.25 * 30.0, 16.0 - 40.0 + 0.25 * 40.0],
    ];
    assert_eq!(r.get(out, 12), want.concat());
    // On top of a residual, in place.
    let h: Vec<f32> = (0..12).map(|i| i as f32 * 100.0).collect();
    r.b.write(out, &f32_to_bf16_bytes(&h)).unwrap();
    let before = r.get(out, 12);
    r.run(V3Call::GroupedConv(&SpkGroupedConvArgs { add: out, ..a }));
    let sums: Vec<f32> = before.iter().zip(want.concat()).map(|(h, y)| round_bf16(h + y)).collect();
    assert_eq!(r.get(out, 12), sums);
    for (a, why) in [
        (SpkGroupedConvArgs { groups: 3, ..a }, "2 taps in 3 groups on rows of 4"),
        (SpkGroupedConvArgs { dyn_stride: 3, ..a }, "kernels in rows of 3"),
        (SpkGroupedConvArgs { taps: 0, ..a }, "0 taps"),
        (SpkGroupedConvArgs { out: x, ..a }, "2 taps"),
    ] {
        let said = r.launch(V3Call::GroupedConv(&a)).unwrap_err().to_string();
        assert!(said.contains(why), "expected `{why}`: {said}");
    }
}

/// Three rows of five logits, two candidates in each, and what a token says about the one after it.
#[test]
fn a_draft_depends_on_the_draft_before_it() {
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let logits = r.f32s(&[0.0, 3.0, 2.0, 1.0, -5.0, /* */ 4.0, 0.0, 0.0, 3.5, 3.0, /* */ 1.0, 1.0, 0.0, 1.0, 0.5]);
    let hidden = r.bf16s(&[1.0, 0.0, /* */ 1.0, 1.0, /* */ 0.0, 0.0]);
    let before = r.bf16s(&[0.0, 0.0, /* */ 0.0, 0.0, /* */ 1.0, 2.0, /* */ 0.0, 0.0, /* */ 2.0, 0.0]);
    let after = r.bf16s(&[-1.0, 0.0, /* */ 0.0, 9.0, /* */ 1.0, 0.0, /* */ 8.0, 0.25, /* */ 100.0, 100.0]);
    let ctl = SpkStepCtl { window_ids: [4, 7, 7, 7, 7, 7, 7, 7], position: 11, ..Default::default() };
    r.b.write(r.ctl, &ctl.to_bytes()).unwrap();
    let a = SpkSelectDraftsArgs { ctl: r.ctl, logits, hidden, before, after, rows: 3, vocab: 5, rank: 2, top_k: 2 };
    r.run(V3Call::SelectDrafts(&a));
    let drafts = |r: &mut Rig| SpkStepCtl::from_bytes(&r.read(r.ctl, SpkStepCtl::BYTES)).window_ids;
    // After token 4: token 1 has 3, and token 2 has 2 + 2·1·1 = 4. After token 2: token 0 has 4 − 1,
    // token 3 has 3.5 + 8 + 2·0.25 = 12, and token 4 is no candidate, though it would have had 303. The
    // last row has three equal logits, and the two lower ids of them are its candidates.
    assert_eq!(drafts(&mut r), [4, 2, 3, 0, 7, 7, 7, 7]);
    // Nothing else of the step changes.
    assert_eq!(r.read(r.ctl, SpkStepCtl::BYTES), SpkStepCtl { window_ids: [4, 2, 3, 0, 7, 7, 7, 7], ..ctl }.to_bytes());
    // After a token that says nothing the logits decide, and with one candidate they always do.
    r.b.write(r.ctl, &SpkStepCtl { window_ids: [3, 7, 7, 7, 7, 7, 7, 7], ..ctl }.to_bytes()).unwrap();
    r.run(V3Call::SelectDrafts(&a));
    assert_eq!(drafts(&mut r)[..4], [3, 1, 0, 0]);
    r.b.write(r.ctl, &ctl.to_bytes()).unwrap();
    r.run(V3Call::SelectDrafts(&SpkSelectDraftsArgs { top_k: 1, ..a }));
    assert_eq!(drafts(&mut r)[..4], [4, 1, 0, 0]);
    for (a, why) in [
        (SpkSelectDraftsArgs { rows: 8, ..a }, "8 drafts of 2 candidates out of 5 (a step has room for 7)"),
        (SpkSelectDraftsArgs { top_k: 6, ..a }, "6 candidates out of 5"),
        (SpkSelectDraftsArgs { top_k: 0, ..a }, "0 candidates"),
        (SpkSelectDraftsArgs { ctl: 0, ..a }, "step control block"),
    ] {
        let said = r.launch(V3Call::SelectDrafts(&a)).unwrap_err().to_string();
        assert!(said.contains(why), "expected `{why}`: {said}");
    }
    r.b.write(r.ctl, &SpkStepCtl { window_ids: [5, 0, 0, 0, 0, 0, 0, 0], ..ctl }.to_bytes()).unwrap();
    assert!(r.launch(V3Call::SelectDrafts(&a)).unwrap_err().to_string().contains("token 5 in a table of 5"));
}

/// Passes and steps over a ring that is just long enough for four rows and a window of eight: its launches
/// leave the arena's bits, in the rows between launches and in those of the ring. Half of what a step writes
/// is not kept, and the next one writes over it.
#[test]
fn a_ring_is_an_arena_whose_rows_come_round() {
    const ROWS: u32 = 11;
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let layer = row / LAYERS as u64;
    let mut r = Rig::new(Elem::Bf16, row, 8, ROWS as u64 * row);
    let (arena, ring) = (r.view.kv_rows[0], r.view.ring);
    let inv_freq = r.f32s(&[1.0, 0.3, 0.1, 0.03]);
    let (hq, hkv, hd, stride) = (HQ as u32, HKV as u32, HD as u32, WIDTH as u32);
    let (flat, round) = (r.room(4 * WIDTH), r.room(4 * WIDTH));
    let outs = [r.room(4 * HQ * HD), r.room(4 * HQ * HD)];
    let mut p = 0u64;
    for (i, (rows, step)) in [4, 4, 1, 3, 4].map(|n| (n, false)).into_iter().chain([2, 4, 1, 4, 4, 3, 1, 4].map(|n| (n, true))).enumerate() {
        // The ring is entry 0, whichever entry the step begins at.
        let at = if step { r.step(p, 3, rows) } else { r.pass(p, rows) };
        let x = f32_to_bf16_bytes(&noise(rows as usize * WIDTH, i as u32));
        let ops = SPK_V3_QKV_NORM | SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND;
        let of = SpkQkvArgs { at, inv_freq, eps: 1e-5, q_scale: 3.0, ops, stride, layer: 1, layers: LAYERS, q_heads: hq, ..Default::default() };
        let of = SpkQkvArgs { kv_heads: hkv, head_dim: hd, elem: r.e as u32, ..of };
        r.b.write(flat, &x).unwrap();
        r.b.write(round, &x).unwrap();
        r.run(V3Call::Qkv(&SpkQkvArgs { qkv: flat, ..of }));
        r.run(V3Call::QkvInRing(&SpkInRing { args: SpkQkvArgs { qkv: round, ..of }, ring_rows: ROWS, reserved: 0 }));
        assert_eq!(r.read(flat, x.len()), r.read(round, x.len()), "launch {i}");
        // What a window of eight sees. Rows that were not kept may have the places of those before.
        for q in (p + 1).saturating_sub(8)..p + rows as u64 {
            let (want, got) = (r.read(arena + q * row, row as usize), r.read(ring + q % ROWS as u64 * row, row as usize));
            assert!(got == want && got[layer as usize..2 * layer as usize].iter().any(|b| *b != 0), "launch {i}: position {q}");
        }
        for window in [1, 5, 8] {
            let chain = SpkAttendV3Args { at, q: flat, stride, window, layer: 1, layers: LAYERS, q_heads: hq, kv_heads: hkv, ..Default::default() };
            let chain = SpkAttendV3Args { head_dim: hd, elem: r.e as u32, ..chain };
            r.run(V3Call::Attend(&SpkAttendV3Args { out: outs[0], ..chain }));
            r.run(V3Call::AttendInRing(&SpkInRing { args: SpkAttendV3Args { out: outs[1], ..chain }, ring_rows: ROWS, reserved: 0 }));
            let [want, got] = outs.map(|o| r.read(o, rows as usize * 2 * HQ * HD));
            assert_eq!(got, want, "launch {i}, window {window}");
            let block =
                SpkAttendBlockArgs { at, q: flat, stride, window, layer: 1, layers: LAYERS, q_heads: hq, kv_heads: hkv, head_dim: hd, ..Default::default() };
            r.run(V3Call::AttendBlock(&SpkAttendBlockArgs { out: outs[0], ..block }));
            r.run(V3Call::BlockInRing(&SpkInRing { args: SpkAttendBlockArgs { out: outs[1], ..block }, ring_rows: ROWS, reserved: 0 }));
            let [want, got] = outs.map(|o| r.read(o, rows as usize * 2 * HQ * HD));
            assert_eq!(got, want, "launch {i}: a block, window {window}");
        }
        p += if step { (rows as u64).div_ceil(2) } else { rows as u64 };
    }
    assert!(p > 2 * ROWS as u64);
}

/// A row that a ring no longer has is refused, and not read as the one in its place.
#[test]
fn a_ring_too_short_for_a_launch_is_refused() {
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let mut r = Rig::new(Elem::Bf16, row, 8, 12 * row);
    let (q, out) = (r.room(4 * WIDTH), r.room(4 * HQ * HD));
    let (hq, hkv, hd, stride, elem) = (HQ as u32, HKV as u32, HD as u32, WIDTH as u32, r.e as u32);
    let attend = SpkAttendV3Args { at: r.pass(20, 4), q, out, stride, window: 8, layers: LAYERS, q_heads: hq, ..Default::default() };
    let attend = SpkAttendV3Args { kv_heads: hkv, head_dim: hd, elem, ..attend };
    for (args, ring_rows, why) in [
        (attend, 11, ""),
        // The row at 20 looks back to 13, and the one at 23 has taken the place of that.
        (attend, 10, "position 13, in a ring of 10 rows with those before 24"),
        (SpkAttendV3Args { window: 0, ..attend }, 11, "position 0, in a ring of 11 rows with those before 24"),
        (attend, 3, "4 rows in a ring of 3"),
        (attend, 0, "4 rows in a ring of 0"),
        (attend, 13, "of a ring entry of"),
        (SpkAttendV3Args { layer: LAYERS, ..attend }, 11, "KV layer 3 of 3"),
        (SpkAttendV3Args { at: r.pass(CAPACITY - 3, 4), ..attend }, 11, "in a slot of 320 tokens"),
    ] {
        match r.launch(V3Call::AttendInRing(&SpkInRing { args, ring_rows, reserved: 0 })) {
            Ok(()) => assert!(why.is_empty(), "{ring_rows} rows: expected `{why}`"),
            Err(e) => assert!(!why.is_empty() && e.to_string().contains(why), "expected `{why}`: {e}"),
        }
    }
}

/// After a pass the ring is the state at every position that the pass came by.
#[test]
fn a_pass_leaves_its_ring_in_the_records_it_is_asked_for() {
    let mut r = Rig::new(Elem::Bf16, 8, 8, 24);
    let state: Vec<u8> = (1..=24).collect();
    r.b.write(r.view.ring, &state).unwrap();
    let records = r.bytes(&[0; 72]);
    // From 100 on, the grid is at 128, 192, 256: the first and the third of them.
    let checkpoint_bitmap = r.bytes(&0b101u128.to_le_bytes());
    let at = SpkRowsAt { checkpoint_bitmap, checkpoint_out: records, ..r.pass(100, 200) };
    let said = r.launch(V3Call::KeepRing(&at)).unwrap_err().to_string();
    assert!(said.contains("a ring of 4 entries is no ring of KV rows"), "{said}");
    r.view.ring_entries = 1;
    r.b.write(r.slot, &r.view.to_bytes()).unwrap();
    let pass = r.pass(100, 200);
    r.run(V3Call::KeepRing(&pass));
    assert_eq!(r.read(records, 72), [0; 72]);
    r.run(V3Call::KeepRing(&at));
    assert_eq!(r.read(records, 72), [state.clone(), state.clone(), vec![0; 24]].concat());
    assert_eq!(r.entry(0), state);
}

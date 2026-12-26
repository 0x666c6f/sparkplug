//! Production K08 (../../../kernels/k06_experts.cu, k08_batch.cu, k08_columns.cu) on the CPU:
//! bit-exact parity between k_expert_batch_mxfp4 and k_expert_line, bit-exact W2-by-column parity
//! (O_LINE and O_TILE, far rows and crowded tiles), G-X1 row-alone bit-identity, reduction-order
//! sensitivity, special-bit semantics (E8M0 0 and 255, -0.0, NaN isolation, pruned kAbsent slots),
//! and ReferenceBackend parity. Final real GPU validation remains mandatory.
use sparkplug_core::backend::{SpkColumnsStats, SpkExpertArgs, SpkWeight, SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED, SPK_EXPERT_PREFILL};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::numerics::{e2m1_to_f32, e8m0_to_f32, f16_to_f32, f32_to_f16};
use sparkplug_core::weights::TensorFormat;
use sparkplug_prototype_tests::*;

const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
const GROUPS: usize = 4096 / 32;
const TILE: usize = 256;
const LISTED: usize = 24;
const W2_CODES: usize = 4096 * 768 / 2;
const W2_BYTES: usize = W2_CODES + 768 * GROUPS;
const PARITY: f64 = 5e-3;

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let sum = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(&x, &y)| f(x as f64, y as f64)).sum::<f64>();
    let r = (sum(&|x, y| (x - y) * (x - y)) / sum(&|_, y| y * y)).sqrt();
    assert!(r.is_finite(), "relative error is not finite");
    r
}

fn assert_slice_bits_eq<T: Copy + PartialEq + std::fmt::LowerHex>(got: &[T], want: &[T], what: &str, field: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {field} length differs");
    let mut bad = 0usize;
    let mut first = None;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            bad += 1;
            if first.is_none() {
                first = Some((i, g, w));
            }
        }
    }
    if let Some((i, g, w)) = first {
        panic!("{what}: {bad} of {} {field} elements differ (first at [{i}]: got {g:#x}, want {w:#x})", got.len());
    }
}

fn assert_k08_bit_eq(got: &K08Out, want: &K08Out, what: &str) {
    assert_slice_bits_eq(&got.h, &want.h, what, "h");
    assert_slice_bits_eq(&got.y_bits, &want.y_bits, what, "y");
    assert_slice_bits_eq(&got.out_bits, &want.out_bits, what, "out");
}

fn nano_window(experts: u32, rows: u32, top_k: u32, skew: bool, a: Vec<f32>, salt: u64) -> Window {
    Window {
        geom: NANO,
        experts,
        rows,
        top_k,
        records: records(NANO, experts as usize, salt, |h| 118 + (h % 4) as u8),
        a,
        routes: routes(experts, rows, top_k, skew, salt),
    }
}

/// Records matching crates/sparkplug-cuda/tests/columns.rs: W1 col 0 is -6 so a[row][0] controls h sparsity,
/// and W2 rows have `far(expert)` percent with exponent span 4..=8 (else 0..=3).
fn column_records(experts: usize, far: impl Fn(usize) -> u64, salt: u64) -> Buf {
    let (so, stride) = NANO.mxfp4_sub_offsets();
    let mut b = Buf::new(experts * stride as usize);
    for (i, chunk) in b.bytes_mut().chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(&hash(salt ^ i as u64).to_le_bytes());
    }
    for (e, rec) in b.bytes_mut().chunks_exact_mut(stride as usize).enumerate() {
        for row in rec[..so[1] as usize].chunks_exact_mut(NANO.k_lat / 2) {
            row[0] |= 0x0F;
        }
        for x in &mut rec[so[1] as usize..so[2] as usize] {
            *x = 116 + (*x % 4);
        }
        for (i, row) in rec[so[3] as usize..].chunks_exact_mut(GROUPS).enumerate() {
            let seed = salt ^ (e * 1_000_003 + i) as u64;
            let least = 112 + (hash(seed) % 6) as u8;
            let span = if hash(seed ^ 0xFA5) % 100 < far(e) { 4 + hash(seed ^ 0x51) % 5 } else { hash(seed ^ 0x52) % 4 };
            for (g, x) in row.iter_mut().enumerate() {
                *x = least + (hash(seed ^ ((g as u64 + 1) << 40)) % (span + 1)) as u8;
            }
            (row[0], row[1]) = (least, least + span as u8);
        }
    }
    b
}

/// Reference W2-by-column layout from crates/sparkplug-cuda/tests/columns.rs.
fn ref_w2_by_column(w2: &[u8]) -> (Vec<u8>, SpkColumnsStats) {
    let mut to = vec![0u8; W2_BYTES];
    let (codes, exponents) = w2.split_at(W2_CODES);
    for row in 0..NANO.k_lat {
        for col in 0..NANO.n_mid {
            let code = (codes[row * NANO.n_mid / 2 + col / 2] >> (4 * (col % 2))) & 15;
            to[col * NANO.k_lat / 2 + row / 2] |= code << (4 * (row % 2));
        }
    }
    let mut stats = SpkColumnsStats { experts: 1, ..Default::default() };
    for (part, rows) in to[W2_CODES..].chunks_exact_mut(TILE * GROUPS).zip(exponents.chunks_exact(TILE * GROUPS)) {
        let span = |x: &[u8]| (*x.iter().min().unwrap(), x.iter().max().unwrap() - x.iter().min().unwrap());
        let far = rows.chunks_exact(GROUPS).filter(|x| span(x).1 > 3).count();
        stats.far_rows += far as u32;
        if far > LISTED {
            stats.crowded += 1;
            part.copy_from_slice(rows);
            continue;
        }
        let (bases, places, mark, list) = (GROUPS * TILE / 4, GROUPS * TILE / 4 + TILE, GROUPS * TILE / 4 + 2 * TILE, GROUPS * TILE / 4 + 2 * TILE + GROUPS);
        part[mark..list].fill(255);
        let mut place = 0;
        for (i, x) in rows.chunks_exact(GROUPS).enumerate() {
            let (least, apart) = span(x);
            if apart > 3 {
                (part[bases + i], part[places + i]) = (255, place as u8);
                part[list + place * GROUPS..][..GROUPS].copy_from_slice(x);
                place += 1;
            } else {
                part[bases + i] = least;
                for (g, v) in x.iter().enumerate() {
                    part[g * TILE / 4 + i / 4] |= (v - least) << (2 * (i % 4));
                }
            }
        }
    }
    (to, stats)
}

#[test]
fn fp4_and_e8m0_decoders_match_reference_over_all_256_bytes() {
    for b in 0..=255u32 {
        let (mut p_k06, mut p_batch) = (0u32, 0u32);
        unsafe { k08_emu_decode_pair(b, &mut p_k06, &mut p_batch) };
        let p_col = unsafe { k08_emu_columns_e2m1_pair(b) };
        let lo = f32_to_f16(e2m1_to_f32((b & 15) as u8)) as u32;
        let hi = f32_to_f16(e2m1_to_f32((b >> 4) as u8)) as u32;
        let want = lo | (hi << 16);
        assert_eq!(p_k06, want, "k06 fp4_pair({b:#04x})");
        assert_eq!(p_batch, want, "k08_batch code_pair({b:#04x})");
        assert_eq!(p_col, want, "k08_columns e2m1_pair({b:#04x})");

        let (mut s_k06, mut s_batch) = (0u32, 0u32);
        unsafe { k08_emu_e8m0_bits(b, &mut s_k06, &mut s_batch) };
        let want_s = e8m0_to_f32(b as u8);
        if b == 255 {
            assert_eq!(s_k06, 0x7FC0_0000, "e=255 must be quiet NaN");
            assert_eq!(s_batch, 0x7FC0_0000, "e=255 must be quiet NaN");
            assert!(want_s.is_nan());
        } else {
            assert_eq!(s_k06, want_s.to_bits(), "k06 e8m0_value({b})");
            assert_eq!(s_batch, want_s.to_bits(), "k08_batch scale_of({b})");
            if b == 0 {
                assert_eq!(s_k06, 0x0040_0000, "e=0 must be subnormal 2^-127, never flushed to 0");
            }
        }
    }
}

#[test]
fn line_batch_and_general_match_reference_on_nano_geometry() {
    for (name, a_fn) in [
        ("even", Window::even as fn(u32, usize) -> Vec<f32>),
        ("spread", Window::spread as fn(u32, usize) -> Vec<f32>),
        ("activations", |r, k| Window::activations(r, k, 17)),
    ] {
        for (rows, flags, offset) in [(1u32, 0u32, 0usize), (3, 0, 0), (3, SPK_EXPERT_PREFILL, 0), (2, 0, 64)] {
            let w = nano_window(4, rows, 3, true, a_fn(rows, NANO.k_lat), 41 + rows as u64);
            let want = w.reference_k08();
            let rt = unsafe { emu_runtime(48) };
            let got = unsafe { w.k08_moe_on(rt, &w.records, 0, flags, offset) }.unwrap();
            let (ey, eo) = (rel(&got.y, &want.y), rel(&got.out, &want.out));
            assert!(ey < PARITY && eo < PARITY, "{name}, rows={rows}, flags={flags}, off={offset}: y={ey:e}, out={eo:e}");
            // Pruned slots must be exact +0.0f (kAbsent cleared by k_expert_reduce).
            for t in 0..rows {
                for s in 0..w.top_k {
                    if !w.routes.iter().any(|r| r.token == t && r.slot == s) {
                        let base = (t * w.top_k + s) as usize * NANO.k_lat;
                        assert!(got.y_bits[base..base + NANO.k_lat].iter().all(|&b| b == 0), "pruned slot ({t},{s}) not zeroed");
                    }
                }
            }
        }
    }
}

/// G-X1 row-alone bit-identity and exact bit parity of k_expert_batch_mxfp4 (k08_batch.cu) vs k_expert_line.
#[test]
fn batch_w1_has_exact_bits_of_line_kernel_and_row_alone_gx1() {
    // 9 rows with top_k=3 over 3 experts forces >8 routes on one expert (multi-chunk batch), partial chunks, and pruned slots.
    for (rows, experts, top_k, skew) in [(2u32, 4u32, 3u32, true), (3, 4, 3, false), (9, 3, 3, true)] {
        let w = nano_window(experts, rows, top_k, skew, Window::spread(rows, NANO.k_lat), 101 + rows as u64);
        let batch_48 = w.k08_moe(48, 0).unwrap();
        let batch_2 = w.k08_moe(2, 0).unwrap();
        let line_48 = w.k08_line(48, 0).unwrap();
        let line_2 = w.k08_line(2, 0).unwrap();
        assert_k08_bit_eq(&batch_48, &line_48, &format!("rows={rows}: batch(48) vs line(48)"));
        assert_k08_bit_eq(&batch_48, &batch_2, &format!("rows={rows}: batch(48) vs batch(2)"));
        assert_k08_bit_eq(&line_48, &line_2, &format!("rows={rows}: line(48) vs line(2)"));

        // Every row in the multi-row batch must match running that row alone (G-X1).
        for t in [0u32, rows / 2, rows - 1] {
            let one = Window {
                geom: NANO,
                experts,
                rows: 1,
                top_k,
                records: Buf::of(w.records.bytes()),
                a: w.a[t as usize * NANO.k_lat..(t as usize + 1) * NANO.k_lat].to_vec(),
                routes: w.routes.iter().filter(|r| r.token == t).map(|r| Route { token: 0, ..*r }).collect(),
            };
            let alone = one.k08_moe(48, 0).unwrap();
            let h_off = (t * top_k) as usize * NANO.n_mid;
            let y_off = (t * top_k) as usize * NANO.k_lat;
            let o_off = t as usize * NANO.k_lat;
            assert_eq!(alone.h, batch_48.h[h_off..h_off + top_k as usize * NANO.n_mid], "rows={rows}, t={t}: h vs alone");
            assert_eq!(alone.y_bits, batch_48.y_bits[y_off..y_off + top_k as usize * NANO.k_lat], "rows={rows}, t={t}: y vs alone");
            assert_eq!(alone.out_bits, batch_48.out_bits[o_off..o_off + NANO.k_lat], "rows={rows}, t={t}: out vs alone");
        }
    }

    // Back-to-back calls on the same runtime prove W1/W2 queue ping-pong resets cleanly.
    let rt = unsafe { emu_runtime(4) };
    let w1 = nano_window(3, 3, 2, true, Window::even(3, NANO.k_lat), 201);
    let w2 = nano_window(3, 1, 2, false, Window::spread(1, NANO.k_lat), 202);
    let first = unsafe { w1.k08_moe_on(rt, &w1.records, 0, 0, 0) }.unwrap();
    let second = unsafe { w2.k08_moe_on(rt, &w2.records, 0, 0, 0) }.unwrap();
    let third = unsafe { w1.k08_moe_on(rt, &w1.records, 0, 0, 0) }.unwrap();
    assert_k08_bit_eq(&first, &third, "back-to-back queue reset");
    assert_k08_bit_eq(&second, &w2.k08_moe(48, 0).unwrap(), "second call on shared runtime");
}

/// Built-in red/green reduction-order discriminator: matching orders are bit-identical (GREEN),
/// while mismatched reduction trees (k_expert sequential vs k_expert_line 8-chain) diverge in exact bits (RED)
/// even though both satisfy the 5e-3 relative parity bound.
#[test]
fn reduction_order_red_green_parity_fixture() {
    let w = nano_window(3, 3, 2, true, Window::spread(3, NANO.k_lat), 303);
    let batch = w.k08_moe(48, 0).unwrap();
    let line = w.k08_line(48, 0).unwrap();
    let general = w.k08_moe(48, SPK_EXPERT_PREFILL).unwrap();
    let want = w.reference_k08();

    // GREEN: same 8-chain reduction order -> 0 bit mismatches.
    assert_k08_bit_eq(&batch, &line, "GREEN: k08_batch vs k_expert_line");
    assert!(rel(&batch.y, &want.y) < PARITY && rel(&general.y, &want.y) < PARITY);

    // RED discriminator: different reduction order (k_expert sequential vs k_expert_line 8-chain) must be detected.
    let h_diff = batch.h.iter().zip(&general.h).filter(|(a, b)| a != b).count();
    let y_diff = batch.y_bits.iter().zip(&general.y_bits).filter(|(a, b)| a != b).count();
    assert!(h_diff > 0 && y_diff > 0, "fixture failed to discriminate reduction order: h_diff={h_diff}, y_diff={y_diff}");
}

#[test]
fn special_bits_e8m0_zero_255_neg_zero_nan_and_out_of_range_routes() {
    // 1. E8M0 e=0 (subnormal 2^-127): verify non-zero subnormal scaling is preserved and not flushed to 0.
    {
        let (so, stride) = NANO.mxfp4_sub_offsets();
        let mut rec = Buf::new(stride as usize);
        rec.bytes_mut()[..so[1] as usize].fill(0x77); // E2M1 code 7 = +6.0 everywhere in W1
        rec.bytes_mut()[so[1] as usize..so[2] as usize].fill(0); // E8M0 e=0 (2^-127)
        rec.bytes_mut()[so[2] as usize..so[3] as usize].fill(0x22); // +1.0 in W2
        rec.bytes_mut()[so[3] as usize..].fill(127); // 2^0 = 1.0 in W2
        let a = vec![4096.0f32; 2 * NANO.k_lat]; // 6 * 4096 * 768 * 2^-127 = 1.887e7 * 2^-127 > 0 (subnormal in FP32)
        let w = Window {
            geom: NANO,
            experts: 1,
            rows: 2,
            top_k: 1,
            records: rec,
            a,
            routes: vec![Route { token: 0, slot: 0, expert: 0, weight: 1.0 }, Route { token: 1, slot: 0, expert: 0, weight: 1.0 }],
        };
        let batch = w.k08_moe(48, 0).unwrap();
        let line = w.k08_line(48, 0).unwrap();
        let want = w.reference_k08();
        assert_k08_bit_eq(&batch, &line, "E8M0 e=0 batch vs line");
        assert_eq!(batch.h, want.h, "E8M0 e=0 h matches reference");
        // Verify direct scale_of(0) * 65536.0 is non-zero (not flushed to 0) and exact subnormal.
        let (mut s0, mut s0_b) = (0u32, 0u32);
        unsafe { k08_emu_e8m0_bits(0, &mut s0, &mut s0_b) };
        let scaled = f32::from_bits(s0) * 65536.0f32;
        assert!(scaled > 0.0 && scaled == 2f32.powi(-111), "e=0 subnormal scaling lost: {scaled:e}");
    }

    // 2. E8M0 e=255 (NaN scale): W1 row with e=255 yields NaN -> clamped_relu2(NaN)=0.0; other rows untouched.
    //    W2 row with e=255 yields NaN in y at that output row while other W2 outputs remain finite and identical.
    {
        let mut w = nano_window(2, 2, 1, false, Window::even(2, NANO.k_lat), 404);
        let clean = w.k08_moe(48, 0).unwrap();
        let (so, _) = NANO.mxfp4_sub_offsets();
        // Put e=255 on expert 0, W1 row 5, group 3.
        w.records.bytes_mut()[so[1] as usize + 5 * (NANO.k_lat / 32) + 3] = 255;
        let batch = w.k08_moe(48, 0).unwrap();
        let line = w.k08_line(48, 0).unwrap();
        assert_k08_bit_eq(&batch, &line, "W1 e=255 batch vs line");
        for r in 0..2usize {
            if w.routes.iter().any(|x| x.token == r as u32 && x.expert == 0) {
                assert_eq!(batch.h[r * NANO.n_mid + 5], 0, "W1 e=255 row 5 must clamp NaN to +0.0");
                for o in 0..NANO.n_mid {
                    if o != 5 {
                        assert_eq!(batch.h[r * NANO.n_mid + o], clean.h[r * NANO.n_mid + o], "W1 e=255 leaked to row {o}");
                    }
                }
            }
        }
        // Put e=255 on expert 0, W2 row 7, group 0.
        w.records.bytes_mut()[so[3] as usize + 7 * GROUPS] = 255;
        let batch_w2 = w.k08_moe(48, 0).unwrap();
        let line_w2 = w.k08_line(48, 0).unwrap();
        assert_eq!(batch_w2.h, line_w2.h);
        for (i, (&a, &b)) in batch_w2.y.iter().zip(&line_w2.y).enumerate() {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "W2 e=255 y[{i}]: {a} vs {b}");
        }
        let e0_token = w.routes.iter().find(|r| r.expert == 0).unwrap().token as usize;
        assert!(batch_w2.y[e0_token * NANO.k_lat + 7].is_nan(), "W2 e=255 did not propagate NaN to row 7");
        assert!(batch_w2.y[e0_token * NANO.k_lat + 8].is_finite(), "W2 e=255 leaked to row 8");
    }

    // 3. -0.0 activations produce exact +0.0 bits across batch, line, and W2-by-column.
    {
        let w = nano_window(2, 2, 2, false, vec![-0.0f32; 2 * NANO.k_lat], 505);
        let batch = w.k08_moe(48, 0).unwrap();
        let line = w.k08_line(48, 0).unwrap();
        assert_k08_bit_eq(&batch, &line, "-0.0 batch vs line");
        let (reordered, stats) = k08_reorder_w2_columns(2, NANO, &w.records, 2).unwrap();
        let rt_col = unsafe { emu_runtime(48) };
        let by_col = unsafe { w.k08_moe_on(rt_col, &reordered, stats.aux as u64, 0, 0) }.unwrap();
        assert_k08_bit_eq(&batch, &by_col, "-0.0 batch vs W2-by-column");
        for r in &w.routes {
            let slot = (r.token * w.top_k + r.slot) as usize;
            assert!(batch.h[slot * NANO.n_mid..(slot + 1) * NANO.n_mid].iter().all(|&b| b == 0), "-0.0 produced non-+0.0 h in routed slot {slot}");
        }
        assert!(batch.y_bits.iter().all(|&b| b == 0), "-0.0 produced non-+0.0 y");
        assert!(batch.out_bits.iter().all(|&b| b == 0), "-0.0 produced non-+0.0 out");
    }

    // 4. NaN activation isolation: NaN in row 1 yields all-zero h for row 1 and changes zero bits of rows 0 and 2.
    {
        let mut w = nano_window(3, 3, 2, true, Window::even(3, NANO.k_lat), 606);
        let clean = w.k08_moe(48, 0).unwrap();
        w.a[NANO.k_lat + 13] = f32::NAN;
        let batch = w.k08_moe(48, 0).unwrap();
        let line = w.k08_line(48, 0).unwrap();
        assert_k08_bit_eq(&batch, &line, "NaN activation batch vs line");
        for r in w.routes.iter().filter(|r| r.token == 1) {
            let slot = (r.token * w.top_k + r.slot) as usize;
            assert!(batch.h[slot * NANO.n_mid..(slot + 1) * NANO.n_mid].iter().all(|&b| b == 0), "NaN row 1 slot {slot} h must be all +0.0");
        }
        for t in [0usize, 2] {
            let o = t * NANO.k_lat..(t + 1) * NANO.k_lat;
            assert_eq!(batch.out_bits[o.clone()], clean.out_bits[o], "NaN leaked into row {t}");
        }
    }

    // 5. Out-of-range expert/token/slot entries in Groups record and a token with zero routes.
    {
        let recs = records(NANO, 2, 707, |h| 119 + (h % 3) as u8);
        let (rows, top_k, n_experts) = (2u32, 2u32, 2u32);
        let lay = GroupsLayout::new(n_experts, rows, top_k);
        let mut g = Buf::new(lay.bytes() as usize);
        g.bytes_mut().fill(0);
        let mut put = |off: u64, v: &[i32]| {
            for (i, &x) in v.iter().enumerate() {
                g.bytes_mut()[off as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
            }
        };
        // Group 0: valid expert 0 with one valid route (token 0, slot 1) and one bad slot (token 0, slot 99).
        // Group 1: out-of-range expert 99 with one entry (token 1, slot 0). Token 1 ends up with zero valid routes.
        put(0, &[2]);
        put(lay.expert_off(), &[0, 99]);
        put(lay.count_off(), &[2, 1]);
        put(lay.token_off(), &[0, 0, 1]);
        put(lay.slot_off(), &[1, 99, 0]);
        put(lay.weight_off(), &[0.25f32.to_bits() as i32, 0.5f32.to_bits() as i32, 0.5f32.to_bits() as i32]);

        let a_vals = Window::even(rows, NANO.k_lat);
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let norm_bytes: Vec<u8> = (0..NANO.k_lat).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
        let (a_buf, norm_buf) = (Buf::of(&a_bytes), Buf::of(&norm_bytes));
        let (mut h, mut y, mut out) =
            (Buf::new((rows * top_k) as usize * NANO.n_mid * 2), Buf::new((rows * top_k) as usize * NANO.k_lat * 4), Buf::new(rows as usize * NANO.k_lat * 2));
        h.bytes_mut().fill(0);
        y.bytes_mut().fill(0x55);
        out.bytes_mut().fill(0x55);
        let (so, stride) = NANO.mxfp4_sub_offsets();
        let args = SpkExpertArgs {
            experts: SpkWeight {
                dev: recs.dev(),
                bytes: stride * n_experts as u64,
                format: TensorFormat::Mxfp4 as u32,
                n: NANO.n_mid as u32,
                k: NANO.k_lat as u32,
                stride_bytes: stride,
                sub_offsets: so,
                ..Default::default()
            },
            a: a_buf.dev(),
            groups: g.dev(),
            h: h.dev(),
            y: y.dev(),
            out: out.dev(),
            latent_norm_weight: norm_buf.dev(),
            eps: 1e-6,
            clamp: 16.0,
            rows,
            chunk_rows: 0,
            flags: 0,
            top_k,
        };
        let rt = unsafe { emu_runtime(4) };
        assert_eq!(unsafe { k08_emu_moe(rt, &args) }, 0, "{}", unsafe { last_error(rt) });
        assert!(h.intact() && y.intact() && out.intact());
        let y_bits: Vec<u32> = y.f32s().into_iter().map(f32::to_bits).collect();
        let out_bits = out.u16s();
        // Token 0 slot 0 (unrouted) and Token 1 slots 0..2 (zero valid routes) must be exact +0.0.
        assert!(y_bits[..NANO.k_lat].iter().all(|&b| b == 0));
        assert!(y_bits[2 * NANO.k_lat..].iter().all(|&b| b == 0));
        assert!(out_bits[NANO.k_lat..].iter().all(|&b| b == 0));
        // Token 0 slot 1 (valid route) must be non-zero and finite.
        assert!(y.f32s()[NANO.k_lat..2 * NANO.k_lat].iter().any(|&v| v.abs() > 1e-4));
    }
}

#[test]
fn w2_columns_reordering_and_bit_parity_across_sparsity_and_crowded_tiles() {
    let (_, stride) = NANO.mxfp4_sub_offsets();
    let rec_len = stride as usize;
    let experts = 4u32;

    // 1. Reorder verification: non-crowded (SPK_AUX_W2_COLUMNS) and crowded (SPK_AUX_W2_CROWDED),
    //    all experts at once and 1 expert at a time.
    let few_far = |e: usize| [0u64, 4][e % 2];
    let many_far = |e: usize| [0u64, 4, 33, 100][e % 4];
    for (name, far, want_aux) in [("few_far", few_far as fn(usize) -> u64, SPK_AUX_W2_COLUMNS), ("many_far", many_far, SPK_AUX_W2_CROWDED)] {
        let plain = column_records(experts as usize, far, 808);
        let mut want_bytes = plain.bytes().to_vec();
        let mut want_stats = SpkColumnsStats { aux: want_aux as u32, ..Default::default() };
        for rec in want_bytes.chunks_exact_mut(rec_len) {
            let (cols, one) = ref_w2_by_column(&rec[rec_len - W2_BYTES..]);
            rec[rec_len - W2_BYTES..].copy_from_slice(&cols);
            want_stats.experts += 1;
            want_stats.far_rows += one.far_rows;
            want_stats.crowded += one.crowded;
        }
        assert!(want_stats.far_rows > 0, "{name}: expected far rows");
        assert_eq!(want_stats.crowded > 0, want_aux == SPK_AUX_W2_CROWDED, "{name}: crowded stats mismatch");

        for at_once in [experts as usize, 1] {
            let (reordered, got_stats) = k08_reorder_w2_columns(experts, NANO, &plain, at_once).unwrap();
            assert_eq!(got_stats, want_stats, "{name}, at_once={at_once}: stats");
            assert_eq!(reordered.bytes(), want_bytes.as_slice(), "{name}, at_once={at_once}: reordered bytes");
        }

        // 2. Bit-for-bit parity of W2-by-column vs W2-by-row across sparsity regimes, O_LINE, O_TILE, and NaN.
        let (reordered, stats) = k08_reorder_w2_columns(experts, NANO, &plain, experts as usize).unwrap();
        let rt_plain = unsafe { emu_runtime(48) };
        let rt_col = unsafe { emu_runtime(48) };
        for (z_name, bias, range) in [("most", 36.0f32, 0.02f64..0.25), ("half", 0.0, 0.35..0.65), ("few", -120.0, 0.90..1.01), ("all", 4000.0, 0.0..1e-9)] {
            for (rows, flags) in [(1u32, 0u32), (3, 0), (3, SPK_EXPERT_PREFILL)] {
                if z_name == "few" && rows == 3 && flags == SPK_EXPERT_PREFILL {
                    continue;
                }
                let mut a = Window::spread(rows, NANO.k_lat);
                for row in a.chunks_exact_mut(NANO.k_lat) {
                    row[0] = bias;
                }
                let w = Window {
                    geom: NANO,
                    experts,
                    rows,
                    top_k: 2,
                    records: Buf::of(plain.bytes()),
                    a,
                    routes: routes(experts, rows, 2, true, 909 + rows as u64),
                };
                let want = unsafe { w.k08_moe_on(rt_plain, &plain, 0, flags, 0) }.unwrap();
                let got = unsafe { w.k08_moe_on(rt_col, &reordered, stats.aux as u64, flags, 0) }.unwrap();
                let routed: Vec<usize> = w.routes.iter().map(|r| (r.token * w.top_k + r.slot) as usize).collect();
                let active: usize = routed.iter().map(|&s| want.h[s * NANO.n_mid..][..NANO.n_mid].iter().filter(|&&b| f16_to_f32(b) != 0.0).count()).sum();
                let share = active as f64 / (routed.len() * NANO.n_mid) as f64;
                assert!(range.contains(&share), "{name}, {z_name}, rows={rows}: active share {share}");
                assert_k08_bit_eq(&got, &want, &format!("{name}, {z_name}, rows={rows}, flags={flags}, aux={}", stats.aux));
            }
        }

        // NaN activation row parity by column.
        let mut a_nan = Window::spread(3, NANO.k_lat);
        for row in a_nan.chunks_exact_mut(NANO.k_lat) {
            row[0] = 36.0;
        }
        a_nan[NANO.k_lat + 7] = f32::NAN;
        let w_nan = Window { geom: NANO, experts, rows: 3, top_k: 2, records: Buf::of(plain.bytes()), a: a_nan, routes: routes(experts, 3, 2, true, 999) };
        let want_nan = unsafe { w_nan.k08_moe_on(rt_plain, &plain, 0, 0, 0) }.unwrap();
        let got_nan = unsafe { w_nan.k08_moe_on(rt_col, &reordered, stats.aux as u64, 0, 0) }.unwrap();
        assert_k08_bit_eq(&got_nan, &want_nan, &format!("{name}: NaN activation row by column"));
    }

    // 3. Reorder refuses E8M0 exponent 0 or 255 in W2 without modifying a single byte.
    for bad_exp in [0u8, 255u8] {
        let mut plain = column_records(2, |_| 2, 1111);
        *plain.bytes_mut().last_mut().unwrap() = bad_exp;
        let (after, stats) = k08_reorder_w2_columns(2, NANO, &plain, 2).unwrap();
        assert_eq!((stats.aux, stats.experts), (0, 2), "bad_exp={bad_exp}: must refuse with aux=0");
        assert_eq!(after.bytes(), plain.bytes(), "bad_exp={bad_exp}: must leave tensor unmodified");
    }
}

/// Above a step's 32 rows production gives the calls that k08_prefill.cu takes to its GEMM, which the emulator does not
/// have: they must be refused, or the general kernel would answer for it. Records off a 16-byte boundary are not for the
/// GEMM: production runs `k_expert` on them, and so does the emulator, with the bits of the same rows in smaller calls.
#[test]
fn prefill_gemm_calls_are_refused_and_the_general_fallback_runs() {
    const STEP: usize = 32;
    let w = nano_window(1, STEP as u32 + 1, 1, false, Window::spread(STEP as u32 + 1, NANO.k_lat), 1313);
    let part = |from: usize, to: usize| Window {
        geom: NANO,
        experts: 1,
        rows: (to - from) as u32,
        top_k: 1,
        records: Buf::of(w.records.bytes()),
        a: w.a[from * NANO.k_lat..to * NANO.k_lat].to_vec(),
        routes: w.routes[from..to].iter().map(|r| Route { token: r.token - from as u32, ..*r }).collect(),
    };
    let (by_column, stats) = k08_reorder_w2_columns(1, NANO, &w.records, 1).unwrap();
    assert_eq!(stats.aux, SPK_AUX_W2_COLUMNS as u32);

    // RED without the refusal: each of these came back as `k_expert`'s result.
    let rt = unsafe { emu_runtime(48) };
    for (name, records, aux, flags) in [
        ("plain", &w.records, 0, 0),
        ("plain, flagged", &w.records, 0, SPK_EXPERT_PREFILL),
        ("W2 by column", &by_column, stats.aux as u64, 0),
        ("W2 by column, flagged", &by_column, stats.aux as u64, SPK_EXPERT_PREFILL),
    ] {
        let err = unsafe { w.k08_moe_on(rt, records, aux, flags, 0) }.expect_err(name);
        assert!(err.contains("prefill GEMM"), "{name}: unexpected error: {err}");
    }

    // GREEN: the call that production gives to `k_expert`, on the runtime that refused the others.
    let got = unsafe { w.k08_moe_on(rt, &w.records, 0, 0, 8) }.unwrap();
    for (from, to) in [(0, STEP), (STEP, STEP + 1)] {
        let few = part(from, to).k08_moe(48, SPK_EXPERT_PREFILL).unwrap();
        let what = format!("rows {from}..{to} of the fallback");
        assert_slice_bits_eq(&got.h[from * NANO.n_mid..to * NANO.n_mid], &few.h, &what, "h");
        assert_slice_bits_eq(&got.y_bits[from * NANO.k_lat..to * NANO.k_lat], &few.y_bits, &what, "y");
        assert_slice_bits_eq(&got.out_bits[from * NANO.k_lat..to * NANO.k_lat], &few.out_bits, &what, "out");
    }
    let want = w.reference_k08();
    assert!(rel(&got.y, &want.y) < PARITY && rel(&got.out, &want.out) < PARITY);

    // One row fewer is a step's, not a prefill's: the batch kernel takes it.
    let step = part(0, STEP);
    assert_k08_bit_eq(&step.k08_moe(48, 0).unwrap(), &step.k08_line(48, 0).unwrap(), "32 rows");
}

/// Packed scales are for the kernels of k08_s2.cu, at any number of rows; the emulator does not have those either.
#[test]
fn packed_scale_calls_are_refused() {
    let w = nano_window(1, 1, 1, false, Window::even(1, NANO.k_lat), 1414);
    let rt = unsafe { emu_runtime(4) };
    let err = unsafe { w.k08_moe_on(rt, &w.records, w.records.dev(), 0, 0) }.unwrap_err();
    assert!(err.contains("S2 kernels"), "planes made at load: {err}");
    let packed = SpkWeight { format: TensorFormat::Mxfp4S2 as u32, ..Default::default() };
    assert_ne!(unsafe { k08_emu_moe(rt, &SpkExpertArgs { experts: packed, rows: 1, top_k: 1, ..Default::default() }) }, 0);
    assert!(unsafe { last_error(rt) }.contains("S2 kernels"));
}

#[test]
fn invalid_k08_calls_are_refused() {
    let w = nano_window(2, 2, 2, false, Window::even(2, NANO.k_lat), 1212);
    let rt = unsafe { emu_runtime(4) };

    // W2 by column off a 128-byte line boundary must be refused.
    let (reordered, stats) = k08_reorder_w2_columns(2, NANO, &w.records, 2).unwrap();
    let err = unsafe { w.k08_moe_on(rt, &reordered, stats.aux as u64, 0, 64) }.unwrap_err();
    assert!(err.contains("by column"), "unexpected error: {err}");

    // spk_rt_w2_columns with image smaller than one expert's W2 must fail.
    let (so, stride) = NANO.mxfp4_sub_offsets();
    let mut img = Buf::new(W2_BYTES - 1);
    let weight = SpkWeight {
        dev: w.records.dev(),
        bytes: stride * 2,
        format: TensorFormat::Mxfp4 as u32,
        n: NANO.n_mid as u32,
        k: NANO.k_lat as u32,
        stride_bytes: stride,
        sub_offsets: so,
        ..Default::default()
    };
    let mut st_out = SpkColumnsStats::default();
    assert_ne!(unsafe { k08_emu_w2_columns(rt, &weight, img.bytes_mut().as_mut_ptr(), (W2_BYTES - 1) as u64, &mut st_out) }, 0);
    assert!(unsafe { last_error(rt) }.contains("no expert"));

    // chunk_rows < rows is refused for MXFP4.
    let mut args = SpkExpertArgs { experts: weight, rows: 2, chunk_rows: 1, top_k: 2, ..Default::default() };
    assert_ne!(unsafe { k08_emu_moe(rt, &args) }, 0);
    assert!(unsafe { last_error(rt) }.contains("room for 1 of 2"));

    // k08_emu_batch_w1 refuses rows < 2.
    args.chunk_rows = 0;
    args.rows = 1;
    assert_ne!(unsafe { k08_emu_batch_w1(rt, &args) }, 0);
    assert!(unsafe { last_error(rt) }.contains("not eligible"));
}

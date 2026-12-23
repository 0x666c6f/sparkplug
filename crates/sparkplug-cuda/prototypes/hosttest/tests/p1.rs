//! The native MXFP4 prefill prototype (../../p1_mxf4) on the CPU: what the tensor core is handed is the
//! checkpoint's record bit for bit, activations are digits exact to the grid mxf4.cuh states, the padded groups
//! are K05's routes, and the kernels give the reference's experts.
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::{mxfp4_matrix_decode, ExpertGeom};
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16};
use sparkplug_prototype_tests::*;

const NANO: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
/// The smallest matrices the kernels tile: W1 [512, 768] and W2 [768, 512].
const SMALL: ExpertGeom = ExpertGeom { n_mid: 512, k_lat: 768 };

/// Same number, same bits, except that a sum in the tensor core gives +0 where a table gives −0.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan())
}

/// Every element of W1 and W2 of an MXFP4 record at NemoChonk-Nano's geometry, read by the instruction
/// from the fragments and scale words the kernel hands it, is the reference decode's (e2m1 · 2^(e − 127)).
/// The scales run over all 256 codes, subnormal results, overflow and NaN included.
#[test]
fn a_stock_record_is_the_operand() {
    let rec = records(NANO, 1, 11, |h| h as u8);
    let (so, size) = NANO.mxfp4_sub_offsets();
    for (codes, scales, end, rows, cols) in [(so[0], so[1], so[2], 4096, 768), (so[2], so[3], size, 768, 4096)] {
        let (c, s) = (&rec.bytes()[codes as usize..scales as usize], &rec.bytes()[scales as usize..end as usize]);
        let mut want = mxfp4_matrix_decode(c, s, rows, cols);
        // One MMA sums 64 columns, two blocks: a NaN scale of either makes the sum NaN.
        for pair in want.chunks_exact_mut(64) {
            if pair.iter().any(|v| v.is_nan()) {
                pair.fill(f32::NAN);
            }
        }
        let mut got = vec![f32::NEG_INFINITY; rows * cols];
        unsafe { p1_emu_decode_a(c.as_ptr(), s.as_ptr(), rows as u32, cols as u32, got.as_mut_ptr()) };
        let bad = got.iter().zip(&want).filter(|(g, w)| !same(**g, **w)).count();
        assert_eq!(bad, 0, "[{rows}, {cols}]: {bad} elements differ");
    }
}

/// Activations through the splitting kernel and back through the instruction: x on the grid
/// u = 2^(k + 2 − 3D) of its block, 2^k <= max < 2^(k + 1), rounded to nearest, ties to even.
fn digits_round_trip(d: u32, rows: usize, x: &[f32]) -> Vec<f32> {
    let k = x.len() / rows;
    let xs: Vec<u8> = x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
    let (xs, mut q, mut e) = (Buf::of(&xs), Buf::new(rows * k / 2 * d as usize), Buf::new(rows * k / 32));
    let mut got = vec![f32::NEG_INFINITY; rows * k];
    unsafe {
        p1_emu_digits(d, xs.dev() as *const u16, rows as u32, k as u32, q.bytes_mut().as_mut_ptr(), e.bytes_mut().as_mut_ptr());
        p1_emu_decode_b(d, q.bytes().as_ptr(), e.bytes().as_ptr(), rows as u32, k as u32, got.as_mut_ptr());
    }
    assert!(q.intact() && e.intact());
    got
}

fn check_digits(d: u32, rows: usize, x: &[f32]) -> f64 {
    let got = digits_round_trip(d, rows, x);
    let mut worst = 0f64;
    for (b, (xb, gb)) in x.chunks_exact(32).zip(got.chunks_exact(32)).enumerate() {
        if xb.iter().any(|v| !v.is_finite()) {
            assert!(gb.iter().all(|v| v.is_nan()), "block {b}: a fault was lost");
            continue;
        }
        let max = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        if max == 0.0 {
            assert!(gb.iter().all(|v| *v == 0.0), "block {b}");
            continue;
        }
        let k = max.log2().floor() as i32;
        let k = if (2f64).powi(k) > max as f64 {
            k - 1
        } else if (2f64).powi(k + 1) <= max as f64 {
            k + 1
        } else {
            k
        };
        let u = (2f64).powi(k + 2 - 3 * d as i32);
        for (i, (&v, &g)) in xb.iter().zip(gb).enumerate() {
            let want = (v as f64 / u).round_ties_even() * u;
            assert_eq!(g as f64, want, "D = {d}, block {b}, column {i}: {v:e} on the grid {u:e}");
            assert!(d != 4 || (v.abs() as f64) < (2f64).powi(k) || g == v, "D = 4: an FP16 in the maximum's binade is exact");
            worst = worst.max((g as f64 - v as f64).abs() / max as f64);
        }
    }
    worst
}

/// Every FP16 number, NaN and infinity included, as the largest of its block among smaller random ones.
#[test]
fn four_digits_hold_every_fp16() {
    let rows = 1024usize;
    for part in 0..2usize {
        let mut x = vec![0f32; 32 * 32768];
        for (b, block) in x.chunks_exact_mut(32).enumerate() {
            let top = f16_to_f32((part * 32768 + b) as u16);
            for (i, v) in block.iter_mut().enumerate() {
                let h = hash((b * 64 + i) as u64);
                *v = if i == b % 32 {
                    top
                } else {
                    f16_to_f32(f32_to_f16(if top.is_finite() { top * ((h % 2049) as f32 / 1024.0 - 1.0) } else { h as f32 % 9.0 }))
                };
            }
        }
        let worst = check_digits(4, rows, &x);
        assert!(worst <= (2f64).powi(-11), "{worst:e}");
    }
}

#[test]
fn fewer_digits_are_a_coarser_grid() {
    for d in 1..=3u32 {
        let x: Vec<f32> = Window::activations(64, 1024, d as u64).iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
        let worst = check_digits(d, 64, &x);
        // Half a grid step over the smallest maximum of a binade: 2^(1 − 3D).
        assert!(worst <= (2f64).powi(1 - 3 * d as i32) && worst > (2f64).powi(-1 - 3 * d as i32), "D = {d}: {worst:e}");
    }
}

/// The padded record: an expert's routes in whole groups of W lanes, all of them, in K05's order, live
/// lanes first, and within the capacity K05's record has.
#[test]
fn padded_groups_are_the_routes() {
    let rt = unsafe { emu_runtime(48) };
    // One expert with 16 and with 96 routes: groups that are exactly full, and no empty one behind them.
    let full = [(1u32, 16u32, 1u32, false), (1, 96, 1, false)];
    let more = [(512, 64, 10, true), (512, 1, 10, false), (12, 200, 10, true), (3, 33, 3, false), (1, 100, 1, false), (40, 7, 32, true)];
    for (experts, rows, top_k, skew) in full.into_iter().chain(more) {
        let routes = routes(experts, rows, top_k, skew, experts as u64 * 7 + rows as u64);
        let input = groups(experts, rows, top_k, &routes);
        let lay = GroupsLayout::new(experts, rows, top_k);
        for w in [16u32, 32] {
            let mut out = Buf::new(lay.bytes() as usize);
            assert_eq!(unsafe { p1_emu_pad(rt, w, input.bytes().as_ptr(), out.bytes_mut().as_mut_ptr(), experts, rows, top_k) }, 0, "{}", unsafe {
                last_error(rt)
            });
            assert!(out.intact());
            let v = out.i32s();
            let at = |off: u64, i: u32| v[off as usize / 4 + i as usize];
            let size = v[0] as u32;
            assert!(size <= lay.limit && size * w <= lay.slots, "{size} groups of {w} lanes");
            let mut got = vec![];
            let mut last = None;
            for g in 0..size {
                let (e, c) = (at(lay.expert_off(), g), at(lay.count_off(), g) as u32);
                assert!((1..=w).contains(&c));
                // A group that is not full is its expert's last.
                assert!(g + 1 == size || c == w || at(lay.expert_off(), g + 1) != e);
                assert!(last.is_none_or(|l| l <= e), "experts in increasing order");
                last = Some(e);
                for l in 0..w {
                    let (t, s, x) = (at(lay.token_off(), g * w + l), at(lay.slot_off(), g * w + l), f32::from_bits(at(lay.weight_off(), g * w + l) as u32));
                    if l < c {
                        got.push(Route { token: t as u32, slot: s as u32, expert: e as u32, weight: x });
                    } else {
                        assert_eq!((t, s, x), (-1, -1, 0.0), "a dead lane");
                    }
                }
            }
            let mut want = routes.clone();
            want.sort_by_key(|r| (r.expert, r.token, r.slot));
            assert_eq!(got, want, "{experts} experts, {rows} rows of {top_k}, W = {w}");
        }
    }
}

fn window(geom: ExpertGeom, experts: u32, rows: u32, top_k: u32, salt: u64) -> Window {
    Window {
        geom,
        experts,
        rows,
        top_k,
        records: records(geom, experts as usize, salt, |h| 117 + (h % 4) as u8),
        a: Window::activations(rows, geom.k_lat, salt),
        routes: routes(experts, rows, top_k, true, salt),
    }
}

/// ‖a − b‖ / ‖b‖ over the whole tensor: what the device tests hold K06 to K08 to (src/shadow.rs, `rel`).
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let sum = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(&x, &y)| f(x as f64, y as f64)).sum::<f64>();
    let r = (sum(&|x, y| (x - y) * (x - y)) / sum(&|_, y| y * y)).sqrt();
    assert!(r.is_finite(), "not a number");
    r
}

/// The bound of the device tests of K06 to K08.
const PARITY: f64 = 5e-3;

/// `y` and the normed sum against the reference, for every profile and the given numbers of digits, each
/// below its bound. Returns the larger error per number of digits.
fn against_reference(name: &str, w: &Window, bounds: &[(u32, f64)], sms: i32) -> Vec<f64> {
    let want = w.reference();
    let mut worst = vec![0f64; bounds.len()];
    for (profile, id) in PROFILES {
        for (i, &(d, bound)) in bounds.iter().enumerate() {
            let got = w.prototype(sms, d, id).unwrap();
            let (ey, eo) = (rel(&got.y, &want.y), rel(&got.out, &want.out));
            println!("{name}: {profile}, D = {d}: rel {ey:.1e} (y), {eo:.1e} (out)");
            assert!(ey < bound && eo < bound, "{name}, {profile}, D = {d}: y {ey:e}, out {eo:e}");
            worst[i] = worst[i].max(ey).max(eo);
        }
    }
    worst
}

/// One and two digits are only asked to be recognisable.
#[test]
fn small_windows_match_the_reference() {
    for (i, (experts, rows, top_k)) in [(3u32, 40u32, 3u32), (12, 9, 10), (2, 17, 1)].into_iter().enumerate() {
        let w = window(SMALL, experts, rows, top_k, 100 + i as u64);
        against_reference(&format!("{experts} experts, {rows} rows of {top_k}"), &w, &[(1, 0.6), (2, 0.1), (3, 1e-2), (4, PARITY)], 5);
    }
}

/// The model's matrices over three kinds of activations. Four digits hold the bound twice over; three miss
/// it on every kind, which is why p1_experts.h has them for timing only.
fn at_the_models_geometry(kind: &str, a: Vec<f32>) {
    let mut w = window(NANO, 3, 12, 3, 7);
    w.a = a;
    let e = against_reference(&format!("[4096, 768], {kind}"), &w, &[(3, 1e-2), (4, PARITY / 2.0)], 48);
    assert!(e[0] > PARITY, "three digits would do: {:e}", e[0]);
}

#[test]
fn real_matrices_over_values_of_like_size() {
    at_the_models_geometry("like size", Window::even(12, 768));
}

#[test]
fn real_matrices_over_values_of_many_sizes() {
    at_the_models_geometry("many sizes", Window::spread(12, 768));
}

#[test]
fn real_matrices_over_a_few_large_channels() {
    at_the_models_geometry("a few large channels", Window::activations(12, 768, 7));
}

/// G-X1's condition: a row's results are, bit for bit, those it has alone, whatever tokens and routes
/// it shares its tiles with and on however many SMs the grid runs.
#[test]
fn a_row_has_the_bits_it_has_alone() {
    let w = window(SMALL, 3, 37, 3, 21);
    let kl = w.geom.k_lat;
    for (profile, id) in PROFILES {
        let all = w.prototype(48, 4, id).unwrap();
        let few = w.prototype(3, 4, id).unwrap();
        assert!(all.y.iter().zip(&few.y).all(|(a, b)| a.to_bits() == b.to_bits()), "{profile}: another grid, other bits");
        for t in [0usize, 16, 36] {
            let mut one = window(SMALL, 3, 1, 3, 21);
            one.a = w.a[t * kl..(t + 1) * kl].to_vec();
            one.routes = w.routes.iter().filter(|r| r.token == t as u32).map(|r| Route { token: 0, ..*r }).collect();
            let alone = one.prototype(48, 4, id).unwrap();
            let (y, o) = (&all.y[t * 3 * kl..(t + 1) * 3 * kl], &all.out[t * kl..(t + 1) * kl]);
            assert!(alone.y.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()), "{profile}, row {t}: y");
            assert!(alone.out.iter().zip(o).all(|(a, b)| a.to_bits() == b.to_bits()), "{profile}, row {t}: out");
        }
    }
}

/// A NaN among the activations makes the row what the reference makes of it (the ReLU of W1's NaN is 0,
/// there and in production), and changes no bit of any other row.
#[test]
fn a_fault_stays_in_its_row() {
    let mut w = window(SMALL, 2, 20, 2, 5);
    let kl = w.geom.k_lat;
    let clean: Vec<Out> = PROFILES.iter().map(|p| w.prototype(4, 4, p.1).unwrap()).collect();
    w.a[4 * kl + 100] = f32::NAN;
    let want = w.reference();
    for ((profile, id), clean) in PROFILES.into_iter().zip(clean) {
        let got = w.prototype(4, 4, id).unwrap();
        for t in 0..20 {
            let row = t * kl..(t + 1) * kl;
            if t == 4 {
                assert!(clean.out[row.clone()].iter().any(|v| *v != 0.0));
                assert!(got.out[row.clone()].iter().zip(&want.out[row]).all(|(a, b)| same(*a, *b)), "{profile}: the row with the fault");
            } else {
                assert!(got.out[row.clone()].iter().zip(&clean.out[row]).all(|(a, b)| a.to_bits() == b.to_bits()), "{profile}, row {t}");
            }
        }
    }
}

/// The ISA leaves the accumulation's order and rounding open: with an FP32 rounding after each of the 64
/// products instead of one, the results stay within parity.
#[test]
fn the_accumulators_rounding_does_not_matter() {
    let w = window(SMALL, 3, 40, 3, 100);
    unsafe { p1_emu_rounding(1) };
    against_reference("a rounding per product", &w, &[(4, PARITY)], 5);
    unsafe { p1_emu_rounding(0) };
}

#[test]
fn what_does_not_fit_is_refused() {
    let w = window(SMALL, 2, 4, 2, 5);
    assert!(w.prototype(4, 5, 0).err().expect("five digits").contains("5 digits"));
    assert!(w.prototype(4, 4, 3).err().expect("no such profile").contains("profile 3"));
    let odd = window(ExpertGeom { n_mid: 256, k_lat: 512 }, 2, 4, 2, 5);
    assert!(odd.prototype(4, 4, 2).err().expect("512 rows are not tiles of 384").contains("whole tiles"));
}

//! The scalar instructions of emu/arith.h have the device's bits: fused, rounded once to nearest even, with subnormals
//! kept. Every expected number of the tables is worked out by hand from the exact result; Rust's own `mul_add` and
//! `sparkplug_core::numerics` are the second opinion over many more.
use sparkplug_core::numerics::{f16_to_f32, f32_to_f16};
use sparkplug_prototype_tests::*;

const NAN: u32 = 0x7FFF_FFFF;
const INF: u32 = 0x7F80_0000;
const MAX: u32 = 0x7F7F_FFFF;
const NEG: u32 = 0x8000_0000;

/// The bits of m · 2^e, which has to be an FP32.
fn n(m: i32, e: i32) -> u32 {
    let v = m as f64 * 2f64.powi(e);
    assert_eq!((v as f32) as f64, v, "{m} · 2^{e} is no FP32");
    (v as f32).to_bits()
}

fn fma(a: u32, b: u32, c: u32) -> u32 {
    let r = unsafe { emu_fma(a, b, c) };
    assert_eq!(r, unsafe { emu_fmaf(a, b, c) }, "fmaf and __fmaf_rn are one instruction");
    r
}

fn table(rows: &[(&str, u32, u32, u32, u32)]) {
    for &(what, a, b, c, want) in rows {
        // The order of the factors and the signs of both change nothing.
        for (a, b, c, want) in [(a, b, c, want), (b, a, c, want), (a ^ NEG, b ^ NEG, c, want)] {
            assert_eq!(fma(a, b, c), want, "{what}: {a:#010x} · {b:#010x} + {c:#010x} = {:#010x}, not {want:#010x}", fma(a, b, c));
        }
    }
}

/// 2^36 + 1 = 1774001 · 38737 and 2^36 − 1 = 262143 · 262145: a product a little above or below a power of two, by
/// less than an FP64 as large as `c` can tell.
const OVER: (i32, i32) = (1_774_001, 38_737);
const UNDER: (i32, i32) = (262_143, 262_145);

#[test]
fn a_tie_goes_to_the_even_neighbour_and_nothing_else_is_a_tie() {
    let one = n(1, 0);
    table(&[
        ("1 + half a step", n(1, -24), one, one, one),
        ("one step above 1, and half a step", n(1, -24), one, one + 1, one + 2),
        ("a little more than half a step", n(OVER.0, -30), n(OVER.1, -30), one, one + 1),
        ("a little less than half a step", n(UNDER.0, -30), n(UNDER.1, -30), one + 1, one + 1),
        ("below 1 a step is half as long", n(-1, -25), one, one, one),
        ("a little more than half of that", n(-OVER.0, -30), n(OVER.1, -31), one, one - 1),
        ("a little less, from the odd neighbour", n(-UNDER.0, -30), n(UNDER.1, -31), one - 1, one - 1),
        ("a sum far below the last place", n(1, -80), n(1, -60), one, one),
        ("a product with a tie of its own", n(4097, -12), n(4097, -12), 0, n(4098 * 2048, -23)),
        ("the same tie, broken by the sum", n(4097, -12), n(4097, -12), n(1, -149), n(4098 * 2048, -23) + 1),
        ("the same, to the other side", n(4097, -12), n(4097, -12), n(-1, -149), n(4098 * 2048, -23)),
    ]);
}

/// (1 + 2^-12)² = 1 + 2^-11 + 2^-24: the last term is what a rounded product has lost.
#[test]
fn one_rounding_and_two_are_different_instructions() {
    let (x, minus) = (n(4097, -12), n(-2049, -11));
    assert_eq!(fma(x, x, minus), n(1, -24));
    assert_eq!(unsafe { emu_mul_add(x, x, minus) }, 0, "__fadd_rn(__fmul_rn()) was fused");
}

#[test]
fn subnormals_are_kept_and_rounded_where_they_end() {
    let (least, normal) = (1u32, 0x0080_0000u32);
    let half = n(1, -1);
    table(&[
        ("half of the least number", least, half, 0, 0),
        ("one and a half of it", 3, half, 0, 2),
        ("two and a half of it", 5, half, 0, 2),
        ("half of it from two normal numbers", n(1, -75), n(1, -75), 0, 0),
        ("a little more than half", n(8_388_609, -98), n(1, -75), 0, 1),
        ("half of it on top of one", n(1, -75), n(1, -75), least, 2),
        ("a little less on top of one", n(16_777_215, -99), n(1, -75), least, 1),
        ("the last subnormal and half a step", n(1, -75), n(1, -75), normal - 1, normal),
        ("the first normal and half a step", n(1, -75), n(1, -75), normal, normal),
        ("a little more, lost in FP64", n(OVER.0, -93), n(OVER.1, -93), normal, normal + 1),
        ("a little less, lost in FP64", n(UNDER.0, -93), n(UNDER.1, -93), normal + 1, normal + 1),
        ("a subnormal factor counts", least, n(1, 127), 0, n(1, -22)),
        ("a subnormal addend counts", n(1, -126), n(1, 0), NEG | least, normal - 1),
        ("a difference that is subnormal", n(3, -126), n(1, 0), n(-5, -127), n(1, -127)),
        ("too small, and negative", n(-1, -75), n(1, -75), 0, NEG),
    ]);
}

#[test]
fn overflow_is_decided_once() {
    let one = n(1, 0);
    table(&[
        ("the largest number and half a step", n(1, 103), one, MAX, INF),
        ("a little less than half a step", n(UNDER.0, 33), n(UNDER.1, 34), MAX, MAX),
        ("a quarter", n(1, 102), one, MAX, MAX),
        ("a product too large by itself", n(1, 64), n(1, 64), n(-1, 127), n(1, 127)),
        ("the largest square", MAX, MAX, 0, INF),
        ("and with nothing to bring it back", MAX, MAX, MAX | NEG, INF),
        ("negative", n(-1, 103), one, MAX | NEG, INF | NEG),
    ]);
}

#[test]
fn infinities_nans_and_zeros() {
    let one = n(1, 0);
    table(&[
        ("∞ · 1 + 1", INF, one, one, INF),
        ("1 · 1 − ∞", one, one, INF | NEG, INF | NEG),
        ("∞ − ∞", INF, one, INF | NEG, NAN),
        ("∞ · 0", INF, 0, one, NAN),
        ("∞ · 0 + NaN", INF, 0, 0x7FC0_1234, NAN),
        ("a NaN factor", 0x7FC0_1234, one, one, NAN),
        ("a negative one", 0xFFC0_0001, one, one, NAN),
        ("a signalling one", 0x7F80_0001, one, one, NAN),
        ("a NaN addend", one, one, 0xFF80_0001, NAN),
        ("1 − 1", one, one, n(-1, 0), 0),
        ("0 + −0", 0, one, NEG, 0),
        ("−0 + −0", NEG, one, NEG, NEG),
        ("−0 + 0", NEG, one, 0, 0),
    ]);
    for (a, b, c) in [(0xFFC0_0001, one, one), (one, 0x7FC0_1234, one), (one, one, 0xFF80_0001), (INF, 0, one), (INF, one, INF | NEG)] {
        assert_eq!(unsafe { emu_mul_add(a, b, c) }, NAN);
    }
}

/// Operands made to be hard: mantissas of few bits with a sum whose parts are 0 to 63 binades apart, results that are
/// subnormal, and products (2^23 − x)(2^23 + x) = 2^46 − x², which miss half a step of the addend by next to nothing. The
/// plain ways to do without the instruction are wrong for many of them, so the comparison would see either.
#[test]
fn the_same_bits_as_the_hosts_own_fused_multiply_add() {
    let (mut in_fp32, mut in_fp64, mut subnormal, mut infinite) = (0, 0, 0, 0);
    let few = |h: u64, bits: u64| 0x007F_FFFFu32 & !(0x007F_FFFFu32 >> bits.min(23)) & h as u32 | (h >> 40) as u32 & 1;
    let field = |e: i32| (e.clamp(0, 254) as u32) << 23;
    for i in 0..2_000_000u64 {
        let (h, g, k) = (hash(3 * i), hash(3 * i + 1), hash(3 * i + 2));
        let sign = |bit: u32| ((g >> bit & 1) as u32) << 31;
        let ec = if i % 4 == 1 { h % 3 } else { 1 + h % 254 } as i32;
        let c = field(ec) | few(k, h >> 34 & 31) | sign(61);
        let (a, b) = if i % 4 == 2 {
            // Half a step of c is 2^(ec − 151).
            let (x, e) = (1 + (g % 200) as i32, ec - 197);
            (n(8_388_608 - x, e / 2), n(8_388_608 + x, e - e / 2))
        } else {
            // The exponent of the product: anything, that of the least numbers, or that of c less 0 to 63.
            let ep = match i % 4 {
                0 => (h >> 8 & 0xFFFF) as i32 % 380 - 187,
                1 => -118 - (h >> 8 & 0xFFFF) as i32 % 44,
                _ => ec - 127 - (h >> 8 & 63) as i32,
            };
            let ea = (ep + 254) / 2 + (h >> 24 & 7) as i32 - 3;
            (field(ea) | few(g, h >> 27 & 31), field(ep + 254 - ea) | few(g >> 23, h >> 39 & 31))
        };
        let (a, b) = (a | sign(63), b | sign(62));
        let (x, y, z) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
        let want = x.mul_add(y, z).to_bits();
        assert_eq!(fma(a, b, c), want, "{a:#010x} · {b:#010x} + {c:#010x}");
        assert_eq!(unsafe { emu_mul_add(a, b, c) }, (x * y + z).to_bits(), "{a:#010x} · {b:#010x}, then + {c:#010x}");
        in_fp32 += ((x * y + z).to_bits() != want) as u32;
        in_fp64 += (((x as f64 * y as f64 + z as f64) as f32).to_bits() != want) as u32;
        subnormal += (want & !NEG != 0 && want & INF == 0) as u32;
        infinite += (want & !NEG == INF) as u32;
    }
    println!("two roundings in FP32 differ {in_fp32} times, FP64 {in_fp64}; {subnormal} subnormal and {infinite} infinite results");
    assert!(in_fp32 > 10_000 && in_fp64 > 10_000 && subnormal > 100_000 && infinite > 10_000);
}

#[test]
fn a_float_as_an_integer() {
    let to_int = |v: f32| unsafe { emu_float2int(v.to_bits()) };
    for (v, want) in [(0.5, 0), (1.5, 2), (2.5, 2), (-0.5, 0), (-1.5, -2), (-2.5, -2), (0.50000006, 1), (8_388_607.5, 8_388_608)] {
        assert_eq!(to_int(v), want, "{v}");
    }
    for (v, want) in [(2_147_483_520.0, 2_147_483_520), (2_147_483_648.0, i32::MAX), (-2_147_483_648.0, i32::MIN), (-2_147_483_904.0, i32::MIN)] {
        assert_eq!(to_int(v), want, "{v}");
    }
    for (v, want) in [(f32::INFINITY, i32::MAX), (f32::NEG_INFINITY, i32::MIN), (f32::NAN, 0), (-f32::NAN, 0)] {
        assert_eq!(to_int(v), want, "{v}");
    }
}

/// Every FP16, and the FP32 values around it at which the rounding turns.
#[test]
fn a_half_as_a_float_and_back() {
    let half = |v: u32| unsafe { emu_float2half(v) };
    let check = |v: u32| {
        let x = f32::from_bits(v);
        assert_eq!(half(v), if x.is_nan() { 0x7FFF } else { f32_to_f16(x) }, "{v:#010x}");
    };
    for h in 0..=u16::MAX {
        let v = unsafe { emu_half2float(h) };
        let want = f16_to_f32(h);
        if want.is_nan() {
            assert_eq!(v, NAN, "{h:#06x}");
            assert_eq!(half(v), 0x7FFF);
            continue;
        }
        assert_eq!(v, want.to_bits(), "{h:#06x}");
        assert_eq!(half(v), h, "there and back");
        // Halfway to the next one up: 65,520 behind the largest.
        let next = if h & 0x7FFF == 0x7BFF { 65_536.0f32.copysign(want) } else { f16_to_f32(h.wrapping_add(1)) };
        if want.is_finite() {
            let middle = ((want + next) / 2.0).to_bits();
            for v in [middle - 1, middle, middle + 1] {
                check(v);
            }
        }
    }
    for (v, want) in [
        (65_519.996f32, 0x7BFF),
        (65_520.0, 0x7C00),
        (-65_520.0, 0xFC00),
        (f32::MAX, 0x7C00),
        (2f32.powi(-25), 0),
        (2f32.powi(-25) * 1.0000001, 1),
        (-2f32.powi(-25), 0x8000),
    ] {
        assert_eq!(half(v.to_bits()), want, "{v:e}");
    }
    for v in [0x7FC0_0000u32, 0xFFC0_0001, 0x7F80_0001, NAN] {
        assert_eq!(half(v), 0x7FFF);
    }
    (0..500_000).for_each(|i| check(hash(i) as u32));
}

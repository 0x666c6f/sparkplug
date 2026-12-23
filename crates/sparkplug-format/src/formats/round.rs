//! Rounding to FP16 and E4M3, and back, by the bits of a number. What the results are is said by
//! `sparkplug_core::numerics`, whose functions follow the definition with logarithms and powers in FP64. These give
//! the same bits in a few instructions, without a branch, for the loops that run over every weight of a model.

const MAGNITUDE: u32 = 0x7FFF_FFFF;
const INFINITY: u32 = 0x7F80_0000;

/// `numerics::f32_to_f16`: to the nearest, ties to even; infinite from 65,520 on; one NaN for all.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let a = x.to_bits() & MAGNITUDE;
    // Ten bits of the mantissa stay, and a carry out of them goes where it belongs: into the exponent.
    let normal = ((a + 0xFFF + (a >> 13 & 1)) >> 13).wrapping_sub(112 << 10);
    // Below 2⁻¹⁴ the results are whole multiples of 2⁻²⁴.
    let small = (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u32;
    let finite = if a < 0x3880_0000 { small } else { normal };
    let code = if a >= 0x477F_F000 { 0x7C00 } else { finite };
    if a > INFINITY {
        0x7E00
    } else {
        (code | x.to_bits() >> 16 & 0x8000) as u16
    }
}

/// `numerics::f16_to_f32`: exact.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let (sign, a) = ((h as u32 & 0x8000) << 16, (h as u32 & 0x7FFF) << 13);
    // The exponent counts from −15 instead of −127. A small one, whose bits are a small FP32, scales like the others.
    let finite = f32::from_bits(sign | a) * f32::from_bits((127 + 112) << 23);
    match a {
        0..0x0F80_0000 => finite,
        0x0F80_0000 => f32::from_bits(sign | INFINITY),
        _ => f32::NAN,
    }
}

/// `numerics::f32_to_e4m3`: to the nearest, ties to even; ±448 for what lies beyond; one NaN for all.
#[inline]
pub fn f32_to_e4m3(x: f32) -> u8 {
    let bits = x.to_bits() & MAGNITUDE;
    let a = bits.min(0x43E0_0000);
    let normal = ((a + 0x7_FFFF + (a >> 20 & 1)) >> 20).wrapping_sub(120 << 3);
    // Below 2⁻⁶ the results are whole multiples of 2⁻⁹.
    let small = (f32::from_bits(a) * 512.0).round_ties_even() as u32;
    let code = if a < 0x3C80_0000 { small } else { normal };
    if bits > INFINITY {
        0x7F
    } else {
        (code | x.to_bits() >> 24 & 0x80) as u8
    }
}

/// `numerics::e4m3_to_f32`: exact.
#[inline]
pub fn e4m3_to_f32(c: u8) -> f32 {
    let (sign, a) = ((c as u32 & 0x80) << 24, (c as u32 & 0x7F) << 20);
    let finite = f32::from_bits(sign | a) * f32::from_bits((127 + 120) << 23);
    if a == 0x7F << 20 {
        f32::NAN
    } else {
        finite
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sparkplug_core::numerics;

    /// Every result there is, and the numbers around each place where one result gives way to the next: the middle
    /// between two neighbours and what lies just below and just above it.
    #[test]
    fn the_bits_are_those_of_the_definitions() {
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits();
        for h in 0..=u16::MAX {
            assert!(same(f16_to_f32(h), numerics::f16_to_f32(h)), "{h:#06x}");
        }
        for c in 0..=u8::MAX {
            assert!(same(e4m3_to_f32(c), numerics::e4m3_to_f32(c)), "{c:#04x}");
        }
        let check = |bits: u32| {
            for x in [bits.wrapping_sub(1), bits, bits + 1].into_iter().flat_map(|b| [f32::from_bits(b), f32::from_bits(b | 1 << 31)]) {
                assert_eq!(f32_to_f16(x), numerics::f32_to_f16(x), "{x:e} in FP16");
                assert_eq!(f32_to_e4m3(x), numerics::f32_to_e4m3(x), "{x:e} in E4M3");
            }
        };
        for h in 0..0x7C00 {
            let (here, next) = (f16_to_f32(h), if h == 0x7BFF { 65_536.0 } else { f16_to_f32(h + 1) });
            check(here.to_bits());
            check(((here + next) / 2.0).to_bits());
        }
        for c in 0..0x7E {
            check(((e4m3_to_f32(c) + e4m3_to_f32(c + 1)) / 2.0).to_bits());
        }
        // The smallest and the largest numbers, infinity, and what is none. Then some of everything between.
        [0, 1, 0x7F_FFFF, 0x80_0000, 448f32.to_bits(), f32::MAX.to_bits(), INFINITY, f32::NAN.to_bits(), 0x7FFF_FFFE].into_iter().for_each(check);
        (0..=INFINITY).step_by(65_521).for_each(check);
    }
}

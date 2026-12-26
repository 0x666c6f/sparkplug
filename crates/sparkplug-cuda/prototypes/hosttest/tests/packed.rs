//! Direct calls to common.cuh's two packing helpers, with a different value in each lane.
//! Derive the expected codes from adjacent output values, without calling a narrowing conversion.
use sparkplug_core::numerics::f16_to_f32;
use sparkplug_prototype_tests::{emu_pack_bf16, emu_pack_f16};

type Pack = unsafe extern "C" fn(u32, u32) -> u32;

fn pair(pack: Pack, x: u32, y: u32, a: u32, b: u32) {
    // Both functions accept all FP32 bit patterns, including signalling NaNs.
    assert_eq!(unsafe { pack(x, y) }, a | (b << 16), "lo={x:08x} hi={y:08x}");
    assert_eq!(unsafe { pack(y, x) }, b | (a << 16), "lo={y:08x} hi={x:08x}");
}

fn boundaries(pack: Pack, infinity: u32, midpoint: impl Fn(u32) -> u32) {
    for lower in 0..infinity {
        let mid = midpoint(lower);
        let even = lower + (lower & 1);
        for (x, want) in [(mid - 1, lower), (mid, even), (mid + 1, lower + 1)] {
            pair(pack, x, x | 0x8000_0000, want, want | 0x8000);
        }
    }
}

#[test]
fn fp16_rounding_boundaries() {
    boundaries(emu_pack_f16, 0x7c00, |h| {
        let lo = f16_to_f32(h as u16);
        // Continue the finite grid by one step to get the overflow midpoint, 65,520.
        let hi = if h == 0x7bff { 65536.0 } else { f16_to_f32((h + 1) as u16) };
        ((lo + hi) * 0.5).to_bits()
    });
}

#[test]
fn bf16_rounding_boundaries() {
    // Widening a BF16 appends 16 zeros. The halfway bit also works across exponent changes.
    boundaries(emu_pack_bf16, 0x7f80, |h| (h << 16) | 0x8000);
}

#[test]
fn unrelated_lanes_and_special_values() {
    for (pack, one, inf) in [(emu_pack_f16 as Pack, 0x3c00, 0x7c00), (emu_pack_bf16 as Pack, 0x3f80, 0x7f80)] {
        pair(pack, 0x8000_0000, 0x3f80_0000, 0x8000, one);
        pair(pack, 0x7f80_0000, 0xff80_0000, inf, inf | 0x8000);
        pair(pack, 0x0000_0001, 0xff7f_ffff, 0, inf | 0x8000);
    }
    pair(emu_pack_bf16, 0xff81_0001, 0x3f81_8000, 0xffc1, 0x3f82);
    pair(emu_pack_bf16, 0x7f80_0001, 0xffc2_0000, 0x7fc0, 0xffc2);
    // The host emulator uses the canonical FP16 NaN, irrespective of sign or payload.
    pair(emu_pack_f16, 0xff81_0001, 0x3f80_3000, 0x7fff, 0x3c02);
}

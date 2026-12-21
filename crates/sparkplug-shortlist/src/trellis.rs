//! The trellis code of ADR-010 as a screen: the same half-bit rates sparkplug-exl3 gives routed
//! experts, applied to the vocabulary rows. At equal bits its radius is smaller than the uniform
//! quantizer's (11.65 dB against 9.25 dB at 2 bits on a Gaussian row), so it certifies more steps
//! per byte; its kernel decodes a window per weight instead of reading a code.
use sparkplug_exl3::matrix::SEQ;
use sparkplug_exl3::{Codebook, TailBiting, TrellisMatrix, TrellisSpec};

use crate::head::ExactHead;
use crate::screen::QuantizedScreen;
use crate::ShortlistError;

/// The head coded at `half_bits` half-bits per weight with `l_bits` state bits (ADR-010 uses 16;
/// fewer encode faster and lose a few tenths of a dB). Rows and columns must be multiples of 16.
pub fn trellis_screen(head: &ExactHead, half_bits: u32, l_bits: u32) -> Result<QuantizedScreen, ShortlistError> {
    let trellis = |e: sparkplug_exl3::Exl3Error| ShortlistError::Trellis(e.to_string());
    let spec = TrellisSpec::new(l_bits, half_bits, SEQ, Codebook::Inst3).map_err(trellis)?;
    let coded = TrellisMatrix::quantize(head.values(), head.vocab(), head.dim(), spec, TailBiting::TwoPass).map_err(trellis)?;
    let name = format!("trellis {:.1}-bit, L = {l_bits}", half_bits as f64 / 2.0);
    QuantizedScreen::from_decoded(head, 0..head.vocab(), coded.dequantize(), coded.stored_bytes(), name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp::widen;
    use crate::screen::Screen;
    use sparkplug_exl3::synth::gaussian;

    #[test]
    fn the_trellis_screen_has_a_smaller_radius_than_uniform_codes_of_the_same_bits() {
        let (vocab, dim) = (32, 256);
        let head = ExactHead::new(vocab, dim, gaussian(41, vocab * dim)).unwrap();
        let trellis = trellis_screen(&head, 4, 10).unwrap();
        let uniform = QuantizedScreen::uniform(&head, 2).unwrap();
        assert_eq!(trellis.name(), "trellis 2.0-bit, L = 10");
        // 2.0 bits of streams, the scales of the sub-tiles and the rows, a radius per row.
        assert!(trellis.bits_per_weight() > 2.0 && trellis.bits_per_weight() < 2.5, "{} bpw", trellis.bits_per_weight());
        let (t, u) = (-20.0 * trellis.relative_error().log10(), -20.0 * uniform.relative_error().log10());
        assert!(t > u + 1.2, "trellis {t:.2} dB, uniform {u:.2} dB");
        // The bound holds like any other.
        let h = widen(&gaussian(42, dim));
        let (mut score, mut radius) = (vec![0.0; vocab], vec![0.0; vocab]);
        trellis.bounds(&h, &mut score, &mut radius);
        assert!((0..vocab).all(|i| (head.sum(i, &h) - score[i]).abs() <= radius[i]));
        assert!(matches!(trellis_screen(&head, 4, 1), Err(ShortlistError::Trellis(_))));
        let odd = ExactHead::new(3, 256, gaussian(43, 3 * 256)).unwrap();
        assert!(matches!(trellis_screen(&odd, 4, 8), Err(ShortlistError::Trellis(_))));
    }
}

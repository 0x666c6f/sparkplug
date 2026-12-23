//! A sub-tile as a kernel decodes it: lane by lane, from aligned words, without a table (ADR-010
//! "The layout").
//!
//! [`crate::trellis::Decoder`] reads a window at whatever byte it starts. The loads of a device are
//! aligned, and a table of 65,536 values would be one more thing to stream. This is the same decode
//! in the operations a K06 variant has, and what one is compared with. Lane `ℓ` of a warp holds the
//! weights `8·ℓ … 8·ℓ + 7` of the trellis sequence, the elements of its A-operand fragment. Weight
//! `8·ℓ + e` starts at bit `4·ℓ·h + ((e·h) >> 1)`: every lane cuts the same eight windows out of a
//! few aligned 32-bit words, each at its own shift.
//!
//! | Rate | Words per lane | Lanes that read past the end of the bit stream, into its start |
//! |---|---|---|
//! | 1.5 bits | 1 or 2 | 30, 31 |
//! | 2.0 bits | 1 or 2 | 31 |
//! | 2.5, 3.0 and 4.0 bits | 2 | 31 |
//! | 3.5 bits | 2, and 3 in lanes 1, 9, 17 and 25 | 31 |
//!
//! At 16 state bits; a narrower state never needs more.
use crate::matrix::SEQ;
use crate::trellis::TrellisSpec;

/// Lanes of a warp.
pub const LANES: usize = 32;
/// Weights of a lane's fragment.
pub const LANE_WEIGHTS: usize = SEQ / LANES;

/// The aligned 32-bit words that hold the eight windows of one lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneRead {
    /// The first word, counted from the start of the sub-tile's bit stream.
    pub first: usize,
    /// How many words. The word after the last one of the bit stream is its first: the bit stream is circular.
    pub words: usize,
    /// Bit of the first word at which the lane's first window starts.
    pub shift: usize,
}

impl LaneRead {
    /// What lane `lane` reads of a sub-tile coded as `spec`.
    pub const fn new(spec: &TrellisSpec, lane: usize) -> Self {
        let start = spec.offset(LANE_WEIGHTS * lane);
        let end = spec.offset(LANE_WEIGHTS * lane + LANE_WEIGHTS - 1) + spec.l_bits as usize;
        LaneRead { first: start / 32, words: end.div_ceil(32) - start / 32, shift: start % 32 }
    }
}

/// The trellis states of the eight weights of lane `lane`. Panics if there is no such lane, if `stream` is not that of a
/// sub-tile, or if `spec` is not a code that [`TrellisSpec::new`] accepts: the fields of a spec are public.
pub fn states(spec: &TrellisSpec, stream: &[u8], lane: usize) -> [u32; LANE_WEIGHTS] {
    spec.check().expect("a lane decodes a valid code");
    assert_eq!((spec.seq_len, stream.len()), (SEQ, spec.stream_bytes()));
    assert!(lane < LANES, "lane {lane} of a warp of {LANES}");
    let read = LaneRead::new(spec, lane);
    let word = |i: usize| {
        let at = 4 * (i % (stream.len() / 4));
        u32::from_le_bytes([stream[at], stream[at + 1], stream[at + 2], stream[at + 3]])
    };
    let bits = (0..read.words).fold(0u128, |bits, i| bits | (word(read.first + i) as u128) << (32 * i));
    std::array::from_fn(|e| (bits >> (read.shift + spec.offset(e))) as u32 & ((1 << spec.l_bits) - 1))
}

/// The raw code values of the fragment of lane `lane`, computed by the hash. A weight is one of
/// them times the scale of its sub-tile, times the scale of its row.
pub fn fragment(spec: &TrellisSpec, stream: &[u8], lane: usize) -> [f32; LANE_WEIGHTS] {
    states(spec, stream, lane).map(|s| spec.codebook.raw(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::Codebook;
    use crate::synth::random_bytes;
    use crate::trellis::{decode_states, Decoder};

    #[test]
    fn lanes_decode_what_the_window_decoder_decodes() {
        for h in 2..=16u32 {
            for (l, codebook) in [(16, Codebook::Inst3), (14, Codebook::Inst3), (12, Codebook::Mad1), (8, Codebook::Inst3)] {
                let spec = TrellisSpec::new(l, h, SEQ, codebook).unwrap();
                let stream = random_bytes(h as u64, l, spec.stream_bytes());
                let by_lane: Vec<u32> = (0..LANES).flat_map(|lane| states(&spec, &stream, lane)).collect();
                assert_eq!(by_lane, decode_states(&spec, &stream), "L {l}, h {h}");
                let mut decoded = [0f32; SEQ];
                Decoder::new(spec).decode(&stream, &mut decoded);
                let fragments: Vec<f32> = (0..LANES).flat_map(|lane| fragment(&spec, &stream, lane)).collect();
                assert_eq!(fragments, decoded, "L {l}, h {h}");
            }
        }
    }

    /// The bit stream is circular, so lane 32 looked like lane 0.
    #[test]
    #[should_panic(expected = "lane 32 of a warp of 32")]
    fn a_warp_has_32_lanes() {
        let spec = TrellisSpec::recipe(4).unwrap();
        fragment(&spec, &vec![0; spec.stream_bytes()], LANES);
    }

    /// A state of 20 bits was decoded as if the format had one, and one of 32 bits was a shift too far: a panic without a
    /// name in a debug build, and eight states of zero in any other.
    #[test]
    fn a_lane_says_what_is_wrong_with_its_code() {
        let good = TrellisSpec::recipe(4).unwrap();
        let bad = [
            (TrellisSpec { l_bits: 20, ..good }, 64, "state width 20 is outside 2..=16"),
            (TrellisSpec { l_bits: 32, ..good }, 64, "state width 32 is outside 2..=16"),
            (TrellisSpec { l_bits: 0, ..good }, 64, "state width 0 is outside 2..=16"),
            (TrellisSpec { half_bits: 0, ..good }, 0, "rate of 0 half-bits is outside 2..=16"),
            (TrellisSpec { half_bits: 64, ..good }, 1024, "rate of 64 half-bits is outside 2..=16"),
            (TrellisSpec { l_bits: 2, half_bits: 16, ..good }, 256, "a shift of 8 bits exceeds the 2-bit state"),
        ];
        for (spec, bytes, what) in bad {
            let stream = vec![0xFF; bytes];
            assert_eq!(stream.len(), spec.stream_bytes(), "{spec:?}: a bit stream of the length such a code would have");
            let decoded = [std::panic::catch_unwind(|| states(&spec, &stream, 3).len()), std::panic::catch_unwind(|| fragment(&spec, &stream, 3).len())];
            for decoded in decoded {
                let message = decoded.expect_err("no states").downcast::<String>().expect("a message");
                assert!(message.starts_with("a lane decodes a valid code") && message.contains(what), "{spec:?}: {message}");
            }
        }
    }

    /// The table of the module, and ADR-010 "The layout".
    #[test]
    fn two_words_hold_a_lane_at_every_rate_but_one() {
        // (half-bits, bits from the first window to the end of the last, lanes that need one word)
        for (h, span, one) in [(3, 26, 8), (4, 30, 16), (5, 33, 0), (6, 37, 0), (7, 40, 0), (8, 44, 0)] {
            let three = if h == 7 { vec![1, 9, 17, 25] } else { vec![] };
            let wrap = if h == 3 { vec![30, 31] } else { vec![31] };
            let spec = TrellisSpec::recipe(h).unwrap();
            assert_eq!(spec.offset(LANE_WEIGHTS - 1) + 16, span, "h {h}");
            let reads: Vec<LaneRead> = (0..LANES).map(|lane| LaneRead::new(&spec, lane)).collect();
            assert!(reads.iter().enumerate().all(|(lane, r)| 32 * r.first + r.shift == 4 * lane * h as usize), "h {h}: a lane starts 4·h bits after the last");
            let lanes = |what: &dyn Fn(&LaneRead) -> bool| -> Vec<usize> { (0..LANES).filter(|&lane| what(&reads[lane])).collect() };
            assert_eq!(lanes(&|r| r.words == 1).len(), one, "h {h}: lanes that need one word");
            assert_eq!(lanes(&|r| r.words > 2), three, "h {h}: lanes that need a third word");
            assert!(reads.iter().all(|r| r.words <= 3), "h {h}");
            assert_eq!(lanes(&|r| r.first + r.words > spec.stream_bytes() / 4), wrap, "h {h}: lanes that wrap");
            // Narrower states end earlier, so no lane reads more.
            for l in [12, 14] {
                let narrow = TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap();
                assert!((0..LANES).all(|lane| LaneRead::new(&narrow, lane).words <= reads[lane].words), "L {l}, h {h}");
            }
        }
    }
}

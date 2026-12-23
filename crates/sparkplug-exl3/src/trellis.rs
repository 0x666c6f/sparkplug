//! The half-bit bitshift trellis: parameters, the Viterbi encoder with tail-biting and the
//! window decoder (ADR-010 "Decision details").
//!
//! The stream of a sequence of `T` weights holds `T · h / 2` bits and is circular. Weight `i`
//! owns the `L`-bit window that starts at bit `offset(i) = (i · h) >> 1`, least significant bit
//! first, wrapping at the end of the stream. Moving from weight `i` to `i + 1` shifts the window
//! by `advance(i)` bits: the state loses its low `advance(i)` bits and gains as many new high
//! bits, so every state has `2^advance(i)` predecessors that are contiguous in state order and
//! are shared by the `2^advance(i)` states with the same low part. The encoder takes one minimum
//! per low part, which makes a Viterbi step cost `2^L` operations at every rate (`viterbi.rs`).
use crate::codebook::Codebook;
use crate::viterbi::Viterbi;
use crate::Exl3Error;

/// Parameters of one trellis code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrellisSpec {
    /// State width `L` in bits (2..=16).
    pub l_bits: u32,
    /// Rate `h` in half-bits per weight (2..=16): 5 is 2.5 bits per weight.
    pub half_bits: u32,
    /// Weights per trellis sequence; 256 is one 16×16 sub-tile.
    pub seq_len: usize,
    /// The code that gives a state its value.
    pub codebook: Codebook,
}

impl TrellisSpec {
    /// Checks the parameters: the stream is a whole number of bytes, at least `L` bits long,
    /// and half a sequence is an even number of weights, so rotating by it keeps the shift pattern.
    pub fn new(l_bits: u32, half_bits: u32, seq_len: usize, codebook: Codebook) -> Result<Self, Exl3Error> {
        let spec = TrellisSpec { l_bits, half_bits, seq_len, codebook };
        if !(2..=16).contains(&l_bits) {
            return Err(Exl3Error::Spec(format!("state width {l_bits} is outside 2..=16")));
        }
        if !(2..=16).contains(&half_bits) {
            return Err(Exl3Error::Spec(format!("rate of {half_bits} half-bits is outside 2..=16")));
        }
        if half_bits.div_ceil(2) > l_bits {
            return Err(Exl3Error::Spec(format!("a shift of {} bits exceeds the {l_bits}-bit state", half_bits.div_ceil(2))));
        }
        if seq_len < 4 || seq_len % 4 != 0 {
            return Err(Exl3Error::Spec(format!("sequence length {seq_len} is not a positive multiple of 4")));
        }
        if spec.stream_bits() % 8 != 0 || spec.stream_bits() < l_bits as usize {
            return Err(Exl3Error::Spec(format!("a stream of {} bits is not whole bytes of at least {l_bits} bits", spec.stream_bits())));
        }
        Ok(spec)
    }

    /// The code of an ADR-010 recipe at `half_bits`: 16 state bits, 256 weights, 3INST.
    pub fn recipe(half_bits: u32) -> Result<Self, Exl3Error> {
        Self::new(16, half_bits, 256, Codebook::Inst3)
    }

    /// First bit of the window of weight `i`.
    #[inline]
    pub const fn offset(&self, i: usize) -> usize {
        (i * self.half_bits as usize) >> 1
    }

    /// Bits the window moves between weight `i` and weight `i + 1`.
    #[inline]
    pub const fn advance(&self, i: usize) -> u32 {
        (self.offset(i + 1) - self.offset(i)) as u32
    }

    /// Bits of one sequence.
    #[inline]
    pub const fn stream_bits(&self) -> usize {
        self.seq_len * self.half_bits as usize / 2
    }

    /// Bytes of one sequence.
    #[inline]
    pub const fn stream_bytes(&self) -> usize {
        self.stream_bits() / 8
    }

    /// Bits per weight of the trellis streams alone, without scales.
    pub fn rate_bpw(&self) -> f64 {
        self.half_bits as f64 / 2.0
    }
}

/// The `l`-bit window of a circular stream that starts at bit `bit_off`.
#[inline]
pub fn window(stream: &[u8], bit_off: usize, l: u32) -> u32 {
    let n = stream.len();
    let (byte, shift) = (bit_off >> 3, bit_off & 7);
    let acc = stream[byte % n] as u32 | (stream[(byte + 1) % n] as u32) << 8 | (stream[(byte + 2) % n] as u32) << 16;
    (acc >> shift) & ((1u32 << l) - 1)
}

/// Writes the low `nbits` of `value` at bit `bit_off` of a zeroed stream.
#[inline]
fn put_bits(stream: &mut [u8], bit_off: usize, nbits: u32, value: u32) {
    for b in 0..nbits as usize {
        if (value >> b) & 1 == 1 {
            stream[(bit_off + b) >> 3] |= 1 << ((bit_off + b) & 7);
        }
    }
}

/// How the encoder closes the trellis into a circular stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailBiting {
    /// QTIP Algorithm 4: an open pass over the sequence rotated by half its length picks the
    /// bits shared by the last and the first window; a second pass keeps them fixed. Two passes.
    TwoPass,
    /// Tries every value of the shared bits: the exact optimum at `2^(L − shift)` passes. Oracle for tests.
    Exhaustive,
}

/// Viterbi encoder of one code, with its buffers.
#[derive(Debug, Clone)]
pub struct Encoder {
    spec: TrellisSpec,
    tail: TailBiting,
    rms: f32,
    /// The search over the unit-rms code values, `raw[state] / rms`.
    viterbi: Viterbi,
    path: Vec<u32>,
    keep: Vec<u32>,
    rotated: Vec<f32>,
}

impl Encoder {
    pub fn new(spec: TrellisSpec, tail: TailBiting) -> Self {
        let code = spec.codebook.table(spec.l_bits);
        Encoder {
            spec,
            tail,
            rms: code.rms,
            viterbi: Viterbi::new(spec, code.raw.iter().map(|&v| v / code.rms).collect()),
            path: vec![0; spec.seq_len],
            keep: Vec::new(),
            rotated: Vec::with_capacity(spec.seq_len),
        }
    }

    pub fn spec(&self) -> TrellisSpec {
        self.spec
    }

    /// Root mean square of the raw code: `stored scale = unit-rms scale / code_rms()`.
    pub fn code_rms(&self) -> f32 {
        self.rms
    }

    /// The states of the last encoded sequence. They mean nothing after a refused one.
    pub fn path(&self) -> &[u32] {
        &self.path
    }

    /// The unit-rms values the last encoded sequence decodes to.
    pub fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.path.iter().map(|&s| self.viterbi.code()[s as usize])
    }

    /// Encodes `x` (in units of the unit-rms code) into `stream` and returns the squared error.
    ///
    /// Refuses weights that are not finite, and weights so large that the squared error of the sequence is not finite in
    /// FP32 (one of 1.9e19 units is enough): no path is better than another then. The stream stays as it was.
    pub fn encode(&mut self, x: &[f32], stream: &mut [u8]) -> Result<f64, Exl3Error> {
        let spec = self.spec;
        if x.len() != spec.seq_len || stream.len() != spec.stream_bytes() {
            return Err(Exl3Error::Shape(format!("sequence of {} weights into {} bytes", x.len(), stream.len())));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Exl3Error::NonFinite);
        }
        let shared_bits = spec.l_bits - spec.advance(spec.seq_len - 1);
        let found = match self.tail {
            TailBiting::TwoPass => {
                let half = spec.seq_len / 2;
                self.rotated.clear();
                self.rotated.extend_from_slice(&x[half..]);
                self.rotated.extend_from_slice(&x[..half]);
                // Position `half` of the rotated sequence is weight 0: its low bits are the bits
                // the last window shares with the first.
                self.viterbi.search(&self.rotated, None, half, &mut self.path);
                let shared = self.path[half] & ((1u32 << shared_bits) - 1);
                self.viterbi.search(x, Some(shared), 0, &mut self.path).is_finite()
            }
            TailBiting::Exhaustive => {
                let mut best = f64::INFINITY;
                for shared in 0..1u32 << shared_bits {
                    let cost = self.viterbi.search(x, Some(shared), 0, &mut self.path);
                    let error = self.squared_error(x);
                    if cost.is_finite() && error < best {
                        best = error;
                        self.keep.clear();
                        self.keep.extend_from_slice(&self.path);
                    }
                }
                if best.is_finite() {
                    self.path.copy_from_slice(&self.keep);
                }
                best.is_finite()
            }
        };
        if !found {
            return Err(Exl3Error::NonFinite);
        }
        stream.fill(0);
        for (i, &s) in self.path.iter().enumerate() {
            let a = spec.advance(i);
            put_bits(stream, spec.offset(i), a, s & ((1u32 << a) - 1));
        }
        debug_assert!(self.path.iter().enumerate().all(|(i, &s)| window(stream, spec.offset(i), spec.l_bits) == s));
        Ok(self.squared_error(x))
    }

    /// The squared error of the values of the path, in FP64.
    fn squared_error(&self, x: &[f32]) -> f64 {
        self.values().zip(x).map(|(v, &xi)| (v as f64 - xi as f64).powi(2)).sum()
    }
}

/// Window decoder of one code. Each weight is one read and one table entry; a device kernel
/// computes the entry with [`Codebook::raw`] instead.
#[derive(Debug, Clone)]
pub struct Decoder {
    spec: TrellisSpec,
    raw: Vec<f32>,
    wrapped: Vec<u8>,
}

impl Decoder {
    pub fn new(spec: TrellisSpec) -> Self {
        Decoder { spec, raw: spec.codebook.table(spec.l_bits).raw, wrapped: Vec::with_capacity(spec.stream_bytes() + 4) }
    }

    /// Decodes one stream into raw code values.
    pub fn decode(&mut self, stream: &[u8], out: &mut [f32]) {
        assert_eq!(stream.len(), self.spec.stream_bytes());
        assert_eq!(out.len(), self.spec.seq_len);
        // The stream followed by its own start: every window is then a plain unaligned read.
        self.wrapped.clear();
        self.wrapped.extend_from_slice(stream);
        self.wrapped.extend(stream.iter().cycle().take(4));
        let mask = (1u32 << self.spec.l_bits) - 1;
        for (i, o) in out.iter_mut().enumerate() {
            let off = self.spec.offset(i);
            let b = off >> 3;
            let word = u32::from_le_bytes([self.wrapped[b], self.wrapped[b + 1], self.wrapped[b + 2], self.wrapped[b + 3]]);
            *o = self.raw[((word >> (off & 7)) & mask) as usize];
        }
    }
}

/// The states of a stream, read window by window.
pub fn decode_states(spec: &TrellisSpec, stream: &[u8]) -> Vec<u32> {
    (0..spec.seq_len).map(|i| window(stream, spec.offset(i), spec.l_bits)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::gaussian;

    fn spec(l: u32, h: u32, t: usize) -> TrellisSpec {
        TrellisSpec::new(l, h, t, Codebook::Inst3).unwrap()
    }

    #[test]
    fn offsets_follow_the_half_bit_rule() {
        for h in 2..=16u32 {
            let s = spec(16, h, 256);
            assert_eq!(s.stream_bits(), 128 * h as usize);
            assert_eq!(s.stream_bytes(), 16 * h as usize);
            let total: u32 = (0..256).map(|i| s.advance(i)).sum();
            assert_eq!(total as usize, s.stream_bits(), "the shifts of one turn are the whole stream");
            for i in 0..256 {
                let want = if h % 2 == 0 || i % 2 == 0 { h / 2 } else { h / 2 + 1 };
                assert_eq!(s.advance(i), want, "h {h}, weight {i}");
            }
        }
        // The rates of ADR-010 and their sequence sizes.
        let bytes: Vec<usize> = [4, 5, 6, 7, 8].iter().map(|&h| spec(16, h, 256).stream_bytes()).collect();
        assert_eq!(bytes, [64, 80, 96, 112, 128]);
    }

    #[test]
    fn invalid_codes_are_rejected() {
        for (l, h, t) in [(1, 4, 256), (17, 4, 256), (16, 1, 256), (16, 17, 256), (2, 6, 256), (8, 4, 6), (8, 5, 4), (16, 2, 8)] {
            assert!(TrellisSpec::new(l, h, t, Codebook::Inst3).is_err(), "L {l}, h {h}, T {t}");
        }
        assert!(TrellisSpec::recipe(5).is_ok());
    }

    #[test]
    fn windows_wrap_around_the_stream() {
        let stream = [0b1010_0101u8, 0xF0, 0x3C];
        assert_eq!(window(&stream, 0, 8), 0xA5);
        assert_eq!(window(&stream, 4, 8), 0x0A);
        assert_eq!(window(&stream, 20, 8), 0x53, "bits 20..24 then bits 0..4");
        let mut out = [0u8; 3];
        put_bits(&mut out, 6, 5, 0b10111);
        assert_eq!(window(&out, 6, 5), 0b10111);
        assert_eq!(out, [0b1100_0000, 0b0000_0101, 0]);
    }

    /// The least squared error over every circular stream, by enumeration. The windows are read
    /// from the stream doubled into one integer, independently of [`window`].
    fn brute_force(s: &TrellisSpec, x: &[f32], rms: f32) -> f64 {
        let table: Vec<f64> = (0..1u32 << s.l_bits).map(|st| (s.codebook.raw(st) / rms) as f64).collect();
        let bits = s.stream_bits();
        let mask = (1u64 << s.l_bits) - 1;
        let offsets: Vec<usize> = (0..s.seq_len).map(|i| s.offset(i)).collect();
        let mut best = f64::INFINITY;
        for v in 0..1u64 << bits {
            let doubled = v | (v << bits);
            let d: f64 = offsets.iter().zip(x.iter()).map(|(&off, &xi)| (table[((doubled >> off) & mask) as usize] - xi as f64).powi(2)).sum();
            best = best.min(d);
        }
        best
    }

    #[test]
    fn exhaustive_tail_biting_is_the_optimum_over_all_streams() {
        // Integer and half-bit rates, 16-bit streams: 65,536 candidates each.
        for (l, h, t, seed) in [(4, 4, 8, 1u64), (5, 4, 8, 2), (6, 2, 16, 3), (4, 8, 4, 4), (3, 4, 8, 5)] {
            let s = spec(l, h, t);
            let mut enc = Encoder::new(s, TailBiting::Exhaustive);
            for trial in 0..4 {
                let x = gaussian(seed * 100 + trial, t);
                let mut stream = vec![0u8; s.stream_bytes()];
                let d = enc.encode(&x, &mut stream).unwrap();
                let want = brute_force(&s, &x, enc.code_rms());
                assert!((d - want).abs() <= 1e-5 * want.max(1e-3), "L {l} h {h} T {t}: Viterbi {d}, enumeration {want}");
            }
        }
    }

    #[test]
    fn half_bit_rate_is_the_optimum_over_all_streams() {
        // h = 3 (1.5 bits) and h = 5 (2.5 bits) on 24- and 20-bit streams: the shift alternates.
        for (l, h, t, seed) in [(4, 3, 16, 7u64), (5, 3, 16, 8)] {
            let s = spec(l, h, t);
            let mut enc = Encoder::new(s, TailBiting::Exhaustive);
            let x = gaussian(seed, t);
            let mut stream = vec![0u8; s.stream_bytes()];
            let d = enc.encode(&x, &mut stream).unwrap();
            let want = brute_force(&s, &x, enc.code_rms());
            assert!((d - want).abs() <= 1e-5 * want.max(1e-3), "L {l} h {h} T {t}: Viterbi {d}, enumeration {want}");
        }
    }

    #[test]
    fn two_pass_tail_biting_is_valid_and_close_to_the_optimum() {
        for h in [4u32, 5, 6, 7, 8] {
            let s = spec(8, h, 64);
            let mut two = Encoder::new(s, TailBiting::TwoPass);
            let mut all = Encoder::new(s, TailBiting::Exhaustive);
            let (mut d_two, mut d_all) = (0.0, 0.0);
            for trial in 0..6 {
                let x = gaussian(40 + trial, 64);
                let mut stream = vec![0u8; s.stream_bytes()];
                let d = two.encode(&x, &mut stream).unwrap();
                // The stream decodes to the path the encoder chose, wrap included.
                assert_eq!(decode_states(&s, &stream), two.path());
                d_two += d;
                let exact = all.encode(&x, &mut stream).unwrap();
                assert!(d >= exact - 1e-6, "two passes cannot beat the optimum");
                d_all += exact;
            }
            assert!(d_two <= 1.10 * d_all, "h {h}: two passes {d_two}, optimum {d_all}");
        }
    }

    #[test]
    fn decoder_reproduces_the_encoder_values() {
        for h in [3u32, 4, 5, 6, 7, 8, 11, 16] {
            let s = spec(10, h, 256);
            let mut enc = Encoder::new(s, TailBiting::TwoPass);
            let mut dec = Decoder::new(s);
            let x = gaussian(900 + h as u64, 256);
            let mut stream = vec![0u8; s.stream_bytes()];
            let d = enc.encode(&x, &mut stream).unwrap();
            let mut raw = vec![0.0f32; 256];
            dec.decode(&stream, &mut raw);
            let want: Vec<f32> = enc.path().iter().map(|&st| s.codebook.raw(st)).collect();
            assert_eq!(raw, want, "h {h}");
            let again: f64 = raw.iter().zip(x.iter()).map(|(&r, &xi)| ((r / enc.code_rms()) as f64 - xi as f64).powi(2)).sum();
            assert!((again - d).abs() <= 1e-6 * d, "h {h}: decoded error {again}, encoder error {d}");
        }
    }

    #[test]
    fn error_falls_with_the_rate_and_with_the_state_width() {
        let x: Vec<Vec<f32>> = (0..24).map(|i| gaussian(7_000 + i, 256)).collect();
        let mse = |l: u32, h: u32| {
            let s = spec(l, h, 256);
            let mut enc = Encoder::new(s, TailBiting::TwoPass);
            let mut stream = vec![0u8; s.stream_bytes()];
            x.iter().map(|seq| enc.encode(seq, &mut stream).unwrap()).sum::<f64>() / (x.len() * 256) as f64
        };
        let by_rate: Vec<f64> = [4, 5, 6, 7, 8].iter().map(|&h| mse(8, h)).collect();
        assert!(by_rate.windows(2).all(|w| w[1] < 0.75 * w[0]), "each half bit removes a quarter of the error or more: {by_rate:?}");
        let (narrow, wide) = (mse(6, 4), mse(10, 4));
        assert!(wide < narrow, "L 10 {wide} against L 6 {narrow}");
        // A 2-bit Lloyd–Max scalar quantizer leaves 0.1175 of a unit Gaussian; the trellis must do better.
        assert!(wide < 0.105, "2.0 bits at L 10 leaves {wide}");
    }

    #[test]
    fn non_finite_weights_are_refused() {
        let s = spec(6, 4, 16);
        let mut enc = Encoder::new(s, TailBiting::TwoPass);
        let mut x = gaussian(3, 16);
        x[5] = f32::NAN;
        assert_eq!(enc.encode(&x, &mut [0u8; 4]), Err(Exl3Error::NonFinite));
    }

    /// The square of such a weight overflows FP32. All paths cost the same then, infinitely much, and the encoder used to
    /// return one that does not close into a bit stream.
    #[test]
    fn a_weight_too_large_to_be_squared_is_refused() {
        for tail in [TailBiting::TwoPass, TailBiting::Exhaustive] {
            for h in [4, 5] {
                let s = spec(6, h, 32);
                let mut enc = Encoder::new(s, tail);
                let fine = gaussian(8, 32);
                let mut want = vec![0u8; s.stream_bytes()];
                enc.encode(&fine, &mut want).unwrap();
                for at in [0, 3, 16, 31] {
                    for large in [2e19, -1e25, f32::MAX] {
                        let mut x = fine.clone();
                        x[at] = large;
                        let mut stream = vec![0xA5u8; s.stream_bytes()];
                        assert_eq!(enc.encode(&x, &mut stream), Err(Exl3Error::NonFinite), "{tail:?}, h {h}: weight {at} is {large:e}");
                        assert!(stream.iter().all(|&b| b == 0xA5), "a refused sequence leaves the stream alone");
                    }
                    // Large, but not too large: the bit stream is that of the path.
                    let mut x = fine.clone();
                    x[at] = 1e19;
                    let mut stream = vec![0u8; s.stream_bytes()];
                    enc.encode(&x, &mut stream).unwrap();
                    assert_eq!(decode_states(&s, &stream), enc.path());
                }
                // Nothing of it stays behind in the buffers.
                let mut stream = vec![0u8; s.stream_bytes()];
                enc.encode(&fine, &mut stream).unwrap();
                assert_eq!(stream, want);
            }
        }
    }
}

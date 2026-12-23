//! The bit streams of the encoder, pinned. This crate is the reference of ADR-010: a device encoder is correct when it
//! writes these, and whatever makes the encoder here faster has to leave them alone.
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_exl3::matrix::SEQ;
use sparkplug_exl3::synth::uniform_at;
use sparkplug_exl3::{Codebook, Encoder, TailBiting, TrellisExpert, TrellisSpec};
use sparkplug_format::checksum::crc32c;

/// `n` weights with a bell-shaped distribution of about unit variance. Sums of uniform variates and no function of a
/// math library, so that every platform starts from the same bits.
fn weights(seed: u64, n: usize) -> Vec<f32> {
    let u = |i: usize, k: u32| uniform_at(seed, k, i as u64);
    (0..n).map(|i| 1.75 * (u(i, 0) + u(i, 1) + u(i, 2) + u(i, 3) - 2.0)).collect()
}

#[test]
fn the_bit_streams_of_the_recipes_are_pinned() {
    // (state bits, half-bits, first eight bytes, CRC-32C of the bit stream, squared error)
    let pinned: [(u32, u32, u64, u32, f64); 8] = [
        (16, 3, 0x9b1e_7d7d_4b7e_7ee9, 0x48d6_7b89, 36.38784799057528),
        (16, 4, 0xd5cf_9f31_ae5c_4d41, 0x22a9_b7de, 15.310382324258999),
        (16, 5, 0xf3af_1796_c2c7_4cde, 0x1c83_9cb9, 8.18670698534132),
        (16, 6, 0x18e0_6c57_3ddc_898d, 0x5243_3acc, 4.458256753436111),
        (16, 7, 0xbb60_792a_a9f6_3bbf, 0x8f48_06ce, 2.0261131062024287),
        (16, 8, 0x9e0d_d9bb_55fa_a89a, 0x6c25_96f5, 1.0899747460808729),
        (14, 3, 0x5934_af7c_7b4e_e044, 0xbaa2_9e3f, 38.691158777001604),
        (14, 4, 0x99c3_371d_acfc_854e, 0xf98b_0164, 16.07279001134819),
    ];
    for (l, h, head, crc, error) in pinned {
        let spec = TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap();
        let mut stream = vec![0u8; spec.stream_bytes()];
        let got = Encoder::new(spec, TailBiting::TwoPass).encode(&weights(h as u64, SEQ), &mut stream).unwrap();
        assert_eq!((u64::from_be_bytes(stream[..8].try_into().unwrap()), crc32c(&stream)), (head, crc), "L {l}, h {h}");
        assert_eq!(got, error, "L {l}, h {h}: the squared error");
    }
}

#[test]
fn a_record_is_pinned() {
    // Scales included: 1.75 bits, a routed expert of eight sub-tiles per matrix.
    let geom = ExpertGeom { n_mid: 64, k_lat: 32 };
    let spec = |h: u32| TrellisSpec::new(12, h, SEQ, Codebook::Inst3).unwrap();
    let (w1, w2) = (weights(100, 64 * 32), weights(101, 32 * 64));
    let record = TrellisExpert::quantize_split(&w1, &w2, geom, spec(3), spec(4), TailBiting::TwoPass).unwrap().to_record();
    assert_eq!((record.len(), crc32c(&record)), (1408, 0xcbab_f787));
}

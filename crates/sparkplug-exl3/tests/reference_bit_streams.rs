//! The bit streams of the encoder, pinned. This crate is the reference of ADR-010: a device encoder is correct when it
//! writes these, and whatever makes the encoder here faster has to leave them alone.
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_exl3::matrix::{rotate_input, SEQ};
use sparkplug_exl3::synth::uniform_at;
use sparkplug_exl3::tensor::write_tensor;
use sparkplug_exl3::{Codebook, Encoder, TailBiting, TrellisExpert, TrellisSpec, TrellisTensor};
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

/// Both codes, state by state: the value of every state a trellis of 16 bits has. The multiplier of 1MAD could change and
/// no test said so, because state 0 does not depend on it.
#[test]
fn the_codes_are_pinned_state_by_state() {
    let table = |code: Codebook| crc32c(&(0..1u32 << 16).flat_map(|state| code.raw(state).to_le_bytes()).collect::<Vec<u8>>());
    assert_eq!((table(Codebook::Inst3), table(Codebook::Mad1)), (0x7cb3_6434, 0x369d_4e22));
    let bits = |code: Codebook| [0, 1, 2, 0xFFFF].map(|state| code.raw(state).to_bits());
    assert_eq!(bits(Codebook::Mad1), [0xbfa0_376d, 0xbf56_c6d7, 0xbeda_3da9, 0x3ed3_5005]);
    assert_eq!(bits(Codebook::Inst3), [0x3f44_a000, 0xbf6b_5800, 0x3f6e_7000, 0xbe22_0000]);
}

/// Every rate a code has, 1.0 to 8.0 bits, with both codes: the recipes of ADR-010 are six of these thirty.
#[test]
fn the_bit_streams_of_every_rate_and_both_codes_are_pinned() {
    // (half-bits, CRC-32C of the bit stream of 3INST, of 1MAD), at 10 state bits and for the same weights.
    let pinned: [(u32, u32, u32); 15] = [
        (2, 0x1df6_449f, 0xff3e_173a),
        (3, 0xaf58_8adf, 0x2a51_d67f),
        (4, 0xb3c1_9b1d, 0x2c05_86dc),
        (5, 0x0b3d_b387, 0xcd1e_dcd0),
        (6, 0x0de0_dfc3, 0x9a15_2d67),
        (7, 0x9e22_81fe, 0x73f5_96e1),
        (8, 0xc434_2ccf, 0x5544_8919),
        (9, 0x88ee_1b9a, 0x4775_b1df),
        (10, 0x28f1_081f, 0x18af_b74d),
        (11, 0xfe57_c6c9, 0x91c7_e45b),
        (12, 0xda10_03e0, 0x3d2e_4342),
        (13, 0x5196_cb32, 0xc2b5_de11),
        (14, 0x94e1_9536, 0x5cb0_046e),
        (15, 0xa263_95a8, 0x0c98_2725),
        (16, 0xe856_415d, 0x8695_2724),
    ];
    let x = weights(200, SEQ);
    let mut before = [f64::INFINITY; 2];
    for (h, inst3, mad1) in pinned {
        let encoded = [Codebook::Inst3, Codebook::Mad1].map(|codebook| {
            let spec = TrellisSpec::new(10, h, SEQ, codebook).unwrap();
            let mut stream = vec![0u8; spec.stream_bytes()];
            let error = Encoder::new(spec, TailBiting::TwoPass).encode(&x, &mut stream).unwrap();
            (crc32c(&stream), error)
        });
        assert_eq!((encoded[0].0, encoded[1].0), (inst3, mad1), "h {h}");
        // Half a bit more for the same weights is a smaller error, at an odd rate too.
        assert!(encoded[0].1 < before[0] && encoded[1].1 < before[1], "h {h}: {encoded:?} after {before:?}");
        before = [encoded[0].1, encoded[1].1];
    }
}

/// The search over every value of the shared bits is the oracle of the tests, and an encoder too. On these sequences it
/// finds another bit stream than two passes do.
#[test]
fn the_bit_streams_of_both_ways_to_close_a_trellis_are_pinned() {
    // (state bits, half-bits, weights, seed, CRC-32C of the exhaustive bit stream, of the one of two passes)
    let pinned: [(u32, u32, usize, u64, u32, u32); 5] = [
        (8, 4, 64, 516, 0xab47_3653, 0xb3f2_53c5),
        (8, 7, 32, 501, 0xd32f_f37d, 0x98ea_9e7a),
        (6, 3, 64, 505, 0x6632_4aef, 0x0565_ea80),
        (10, 4, 32, 503, 0xf538_39dd, 0xbc9a_b437),
        (5, 2, 64, 522, 0x9888_656c, 0xf9b2_5979),
    ];
    for (l, h, t, seed, exhaustive, two_pass) in pinned {
        let spec = TrellisSpec::new(l, h, t, Codebook::Inst3).unwrap();
        let x = weights(seed, t);
        let encoded = [TailBiting::Exhaustive, TailBiting::TwoPass].map(|tail| {
            let mut stream = vec![0u8; spec.stream_bytes()];
            let error = Encoder::new(spec, tail).encode(&x, &mut stream).unwrap();
            (crc32c(&stream), error)
        });
        assert_eq!((encoded[0].0, encoded[1].0), (exhaustive, two_pass), "L {l}, h {h}, {t} weights");
        assert!(encoded[0].1 < encoded[1].1, "L {l}, h {h}, {t} weights: the optimum {} and two passes {}", encoded[0].1, encoded[1].1);
    }
}

/// A tensor from the weights to its last byte, and back to the weights a kernel multiplies with: rows of four loudnesses,
/// the input rotation, three pairs of rates, two state widths and both codes. The directory, every record with its scales
/// and its padding, and every decoded weight.
#[test]
fn a_tensor_is_pinned() {
    let geom = ExpertGeom { n_mid: 128, k_lat: 64 };
    let coded = [(12, 3, 4, Codebook::Inst3), (12, 5, 5, Codebook::Inst3), (10, 8, 6, Codebook::Mad1)];
    let basis = |seed: u64, rows: usize, cols: usize| {
        let mut w = weights(seed, rows * cols);
        // Powers of two and a three: exact in FP32 on every platform.
        w.chunks_exact_mut(cols).enumerate().for_each(|(r, row)| row.iter_mut().for_each(|v| *v *= [1.0, 0.25, 3.0, 0.03125][r % 4]));
        rotate_input(&mut w, cols);
        w
    };
    let experts: Vec<TrellisExpert> = coded
        .iter()
        .zip(0..)
        .map(|(&(l, h1, h2, codebook), e)| {
            let spec = |h: u32| TrellisSpec::new(l, h, SEQ, codebook).unwrap();
            let (w1, w2) = (basis(300 + 2 * e, 128, 64), basis(301 + 2 * e, 64, 128));
            TrellisExpert::quantize_split(&w1, &w2, geom, spec(h1), spec(h2), TailBiting::TwoPass).unwrap()
        })
        .collect();
    let (directory, bytes) = write_tensor(geom, &experts).unwrap();
    assert_eq!(bytes[..24], [1, 0, 0, 0, 3, 4, 12, 1, 34, 0, 0, 0, 5, 5, 12, 1, 79, 0, 0, 0, 8, 6, 10, 2], "the directory");
    assert!(bytes[24..128].iter().all(|&b| b == 0), "its padding");
    assert_eq!([0, 1, 2].map(|e| directory.range(e)), [128..4352, 4352..10_112, 10_112..17_920]);
    assert_eq!([0, 1, 2].map(|e| crc32c(&bytes[directory.range(e)])), [0x7333_39e6, 0xa090_e173, 0x5d44_8929], "the records");
    assert_eq!((bytes.len(), crc32c(&bytes)), (17_920, 0x015f_6cd7), "the tensor");

    let tensor = TrellisTensor::open(&directory.descriptor("blk.3.moe.experts", 3), &bytes).unwrap();
    tensor.verify().unwrap();
    let decoded = [0, 1, 2].map(|e| {
        let (w1, w2) = tensor.expert(e).unwrap().dequantize();
        crc32c(&w1.into_iter().chain(w2).flat_map(f32::to_le_bytes).collect::<Vec<u8>>())
    });
    assert_eq!(decoded, [0x4369_03ea, 0x6d2a_bba3, 0x7832_3062], "the weights of the records, decoded");
}

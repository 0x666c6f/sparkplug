//! Damaged and invented `TRELLIS_T16` tensors: whatever the bytes are, reading them is an error or an answer, never a panic
//! and never a weight that is not finite. The damage is random and reproducible from its seed.
use rayon::prelude::*;
use sparkplug_core::layouts::ExpertGeom;
use sparkplug_core::weights::TensorDesc;
use sparkplug_exl3::matrix::SEQ;
use sparkplug_exl3::synth::{trellis_expert, uniform_at};
use sparkplug_exl3::tensor::{directory_bytes, write_tensor, Directory};
use sparkplug_exl3::{Codebook, TrellisExpert, TrellisSpec, TrellisTensor};

const GEOM: ExpertGeom = ExpertGeom { n_mid: 128, k_lat: 64 };

/// Random numbers of one test case.
struct Draw {
    seed: u64,
    drawn: u64,
}

impl Draw {
    /// A number below `n`, up to 2^24.
    fn below(&mut self, n: usize) -> usize {
        self.drawn += 1;
        (uniform_at(self.seed, 50, self.drawn) as f64 * n as f64) as usize
    }

    fn one_of<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
}

fn spec(l: u32, h: u32) -> TrellisSpec {
    TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap()
}

/// Four small routed experts at four pairs of rates.
fn tensor() -> (TensorDesc, Vec<u8>) {
    let rates = [(16, 3, 4), (14, 7, 7), (12, 5, 8), (16, 2, 16)];
    let experts: Vec<_> = rates.iter().enumerate().map(|(e, &(l, w1, w2))| trellis_expert(e as u64, GEOM, spec(l, w1), spec(l, w2))).collect();
    let (directory, bytes) = write_tensor(GEOM, &experts).unwrap();
    (directory.descriptor("blk.3.moe.experts", 3), bytes)
}

/// Reads a tensor to its last weight. There is one way to write a tensor: one that reads is one that is written again to
/// the same bytes. Returns whether it reads.
fn read_to_the_end(desc: &TensorDesc, bytes: &[u8]) -> bool {
    let Ok(tensor) = TrellisTensor::open(desc, bytes) else { return false };
    let Ok(()) = tensor.verify() else { return false };
    let experts: Vec<TrellisExpert> = (0..tensor.directory().experts()).map(|e| tensor.expert(e).expect("a verified record")).collect();
    for expert in &experts {
        let (w1, w2) = expert.dequantize();
        assert!(w1.iter().chain(&w2).all(|v| v.is_finite()));
    }
    let (directory, again) = write_tensor(tensor.directory().geom(), &experts).unwrap();
    assert!(&directory == tensor.directory() && again == bytes, "a tensor that reads has one form");
    true
}

#[test]
fn a_damaged_tensor_is_refused_or_read_to_the_end() {
    let (desc, bytes) = tensor();
    assert!(read_to_the_end(&desc, &bytes));
    let read = (0..6_000u64)
        .into_par_iter()
        .filter(|&seed| {
            let mut draw = Draw { seed, drawn: 0 };
            let mut damaged = bytes.clone();
            for _ in 0..1 + draw.below(3) {
                // A third of the damage in the entries of the directory: 32 bytes, which it would hardly ever meet otherwise.
                let at = if draw.below(3) == 0 { draw.below(32) } else { draw.below(bytes.len()) };
                damaged[at] = if draw.below(2) == 0 { damaged[at] ^ 1 << draw.below(8) } else { draw.one_of(&[0, 1, 2, 16, 17, 127, 128, 255]) };
            }
            read_to_the_end(&desc, &damaged)
        })
        .count();
    // Most of a tensor is bit streams, and a changed bit stream is another one.
    assert!(read > 1_000 && read < 5_000, "{read} of 6,000 damaged tensors read");
}

#[test]
fn a_tensor_cut_short_or_with_bytes_behind_it_is_refused() {
    let (desc, bytes) = tensor();
    for len in (0..300).chain((300..bytes.len()).step_by(97)).chain(bytes.len() - 130..bytes.len()) {
        // As the reader finds it when the file ends early, and as a descriptor that says so.
        assert!(!read_to_the_end(&desc, &bytes[..len]), "{len} bytes");
        assert!(!read_to_the_end(&TensorDesc { bytes: len as u64, ..desc.clone() }, &bytes[..len]), "{len} bytes");
    }
    let longer = [&bytes[..], &[0; 128]].concat();
    assert!(!read_to_the_end(&TensorDesc { bytes: longer.len() as u64, ..desc.clone() }, &longer));
}

#[test]
fn an_invented_descriptor_is_refused() {
    let (desc, bytes) = tensor();
    let sizes = [0, 1, 2, 4, 8, 16, 32, 63, 64, 65, 128, 192, 1 << 16, 1 << 24, 1 << 31, u32::MAX - 63, u32::MAX];
    for seed in 0..20_000 {
        let mut draw = Draw { seed, drawn: 1 << 32 };
        let mut invented = desc.clone();
        for _ in 0..1 + draw.below(4) {
            let size = draw.one_of(&sizes);
            match draw.below(8) {
                0 => invented.shape[draw.below(4)] = size,
                1 => invented.role = size as u16,
                2 => invented.format = size as u16,
                3 => invented.rank = size as _,
                4 => invented.bytes = size as u64 * draw.one_of(&[1, 1 << 32]),
                5 => invented.group = size as _,
                6 => invented.sub_offsets[draw.below(4)] = size as u64,
                _ => invented.stride_bytes = size as u64,
            }
        }
        // Where a draw is what was there before, the descriptor is still the one of the tensor.
        assert_eq!(read_to_the_end(&invented, &bytes), invented == desc, "{invented:?}");
    }
}

#[test]
fn an_invented_directory_is_refused() {
    let geoms = [(64, 64), (128, 64), (4096, 768), (0, 64), (64, 0), (100, 64), (1 << 32, 64), (1 << 40, 1 << 40), (usize::MAX & !63, usize::MAX & !63)];
    for seed in 0..20_000 {
        let mut draw = Draw { seed, drawn: 2 << 32 };
        // Bytes a directory has, in no order it could have.
        let len = draw.below(4) * 128 + draw.one_of(&[0, 0, 1, 127]);
        let bytes: Vec<u8> = (0..len).map(|_| draw.one_of(&[0, 0, 1, 1, 2, 3, 4, 8, 14, 16, 17, 255])).collect();
        let (n_mid, k_lat) = draw.one_of(&geoms);
        let experts = draw.one_of(&[0, 1, 2, 16, 17, 512, usize::MAX / 8, usize::MAX]);
        assert!(Directory::read(&bytes, experts, ExpertGeom { n_mid, k_lat }).is_err(), "seed {seed}");
    }
    assert_eq!(directory_bytes(17), 256);
}

/// Records without a tensor around them: whoever reads one says what its shape and its codes are.
#[test]
fn a_record_of_any_shape_and_code_is_refused_or_read_to_the_end() {
    let read = (0..10_000u64)
        .into_par_iter()
        .filter(|&seed| {
            let mut draw = Draw { seed, drawn: 3 << 32 };
            // Half of the cases have a shape and codes that go together, the other half whatever the types hold.
            let any = draw.below(2);
            let sizes: [&[usize]; 2] = [&[16, 32, 48, 64], &[0, 1, 8, 15, 16, 17, 64, 1 << 20, 1 << 32, 1 << 60, usize::MAX & !15, usize::MAX]];
            let geom = ExpertGeom { n_mid: draw.one_of(sizes[any]), k_lat: draw.one_of(sizes[any]) };
            let mut code = || TrellisSpec {
                l_bits: draw.one_of([&[8, 12, 14, 16][..], &[0, 1, 2, 16, 17, u32::MAX]][any]),
                half_bits: draw.one_of([&[2, 3, 4, 5, 7, 8, 16][..], &[0, 1, 4, 5, 16, 17, u32::MAX]][any]),
                seq_len: draw.one_of([&[SEQ][..], &[SEQ, SEQ, 0, 64, usize::MAX]][any]),
                codebook: draw.one_of(&[Codebook::Inst3, Codebook::Mad1]),
            };
            let (w1, w2) = (code(), code());
            // A record of the right size, if it has one that is worth allocating.
            let valid = w1.check().and(w2.check()).is_ok() && geom.n_mid.max(geom.k_lat) <= 64;
            let len = if valid { TrellisExpert::split_record_size(geom, &w1, &w2) as usize } else { draw.below(5) * 128 };
            let mut record = vec![0u8; len];
            for _ in 0..draw.below(3).min(len) {
                record[draw.below(len)] = draw.one_of(&[1, 60, 124, 128, 255]);
            }
            match TrellisExpert::from_split_record(&record, geom, w1, w2) {
                Ok(expert) => {
                    let (d1, d2) = expert.dequantize();
                    assert!(d1.len() == geom.n_mid * geom.k_lat && d1.iter().chain(&d2).all(|v| v.is_finite()));
                    assert_eq!(expert.to_record(), record);
                    true
                }
                Err(_) => false,
            }
        })
        .count();
    assert!(read > 1_000 && read < 5_000, "{read} of 10,000 records read");
}

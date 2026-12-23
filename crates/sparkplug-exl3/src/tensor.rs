//! `TRELLIS_T16`: the routed experts of one MoE block as one tensor of a `.splug` artifact (ADR-010
//! "The tensor", WEIGHT_FORMAT.md §3.3).
//!
//! ```text
//! [ directory, E × 8 B, padded to a 128-byte line | record 0 | record 1 | … | record E − 1 ]
//! ```
//!
//! A directory entry says where a record starts and how to read it, little-endian:
//!
//! | Offset | Type | Field |
//! |---:|---|---|
//! | 0 | u32 | the first 128-byte line of the record, counted from the start of the tensor |
//! | 4 | u8 | rate of `W1` in half-bits per weight |
//! | 5 | u8 | rate of `W2` |
//! | 6 | u8 | state width `L` |
//! | 7 | u8 | code: 1 = 3INST, 2 = 1MAD |
//!
//! Records follow one another without a gap, in the order of the experts. Two things come from an
//! entry per record instead of one header per tensor:
//!
//! - **A rate per routed expert.** A hybrid recipe ([`crate::recipe`]) gives every routed expert its
//!   own pair of rates. A kernel finds a record of any size with one 8-byte load.
//! - **Records can be encoded again in place.** The size of a record depends on its rates and not on
//!   `L`: an artifact encoded at `L` = 14 becomes one at `L` = 16 expert by expert, and no other
//!   record moves.
//!
//! Where every record lies follows from the rates alone, before a weight is encoded: an encoder that
//! runs for a day writes the records in any order, each into its [`Directory::range`].
//!
//! There is one way to write a tensor. [`TrellisTensor::open`] accepts the descriptor and the
//! directory [`Directory`] would have written for the same rates, and no other.
use rayon::prelude::*;
use sparkplug_core::layouts::{ExpertGeom, ALIGN_TILE, W25_SIGN_MASK};
use sparkplug_core::weights::{TensorDesc, TensorRole};
use std::ops::Range;

use crate::codebook::Codebook;
use crate::matrix::{lines, TrellisExpert, SEQ, SUB};
use crate::trellis::TrellisSpec;
use crate::Exl3Error;

/// The format code of the tensor: the next free one of WEIGHT_FORMAT.md §6. `TensorFormat` gets it with the first
/// kernel that reads it; until then a reader of `.splug` files treats the format as one it does not know.
pub const FORMAT_ID: u16 = 26;
/// Bytes of one directory entry.
pub const ENTRY_BYTES: usize = 8;
/// Columns the input rotation of both matrices works on at a time (WHT64, WEIGHT_FORMAT.md §6.5).
const ROTATED: usize = 64;

/// Bytes of the directory of `experts` records: 4,096 for the 512 of a MoE block. Of more records than a `u64` counts
/// the entries of, `u64::MAX`.
pub const fn directory_bytes(experts: usize) -> u64 {
    lines((experts as u64).saturating_mul(ENTRY_BYTES as u64))
}

/// Where the records of a tensor are and how each is coded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Directory {
    geom: ExpertGeom,
    /// The codes of `W1` and `W2`, record by record.
    specs: Vec<(TrellisSpec, TrellisSpec)>,
    /// The first line of every record, then the end of the last one.
    lines: Vec<u32>,
}

impl Directory {
    /// The directory of the routed experts whose `W1` and `W2` are coded as `specs` says.
    pub fn new(geom: ExpertGeom, specs: &[(TrellisSpec, TrellisSpec)]) -> Result<Self, Exl3Error> {
        let (n, k) = (geom.n_mid, geom.k_lat);
        let too_large = || Exl3Error::Shape(format!("{} records of [{n}, {k}] are more than a tensor holds", specs.len()));
        if specs.is_empty() || n == 0 || k == 0 || n % ROTATED != 0 || k % ROTATED != 0 {
            return Err(Exl3Error::Shape(format!("{} routed experts of [{n}, {k}]: no records, or not whole blocks of {ROTATED} columns", specs.len())));
        }
        // A dimension is a u32 of the descriptor and a line number a u32 of an entry. No rate is below one bit, so a
        // record has n·k/4 bytes or more: a geometry that passes here has sizes that do not overflow.
        let max = u32::MAX as u64;
        if [n, k, specs.len()].iter().any(|&v| v as u64 > max) || n as u64 * k as u64 / 4 > max * ALIGN_TILE {
            return Err(too_large());
        }
        let mut lines = Vec::with_capacity(specs.len() + 1);
        let mut line = directory_bytes(specs.len()) / ALIGN_TILE;
        for (e, (w1, w2)) in specs.iter().enumerate() {
            // The fields of a spec are public: check that this one is a code before its rates become bytes.
            for s in [w1, w2] {
                s.check()?;
                if s.seq_len != SEQ {
                    return Err(Exl3Error::Spec(format!("record {e}: a sub-tile holds {SEQ} weights, the code holds {}", s.seq_len)));
                }
            }
            if (w1.l_bits, w1.codebook) != (w2.l_bits, w2.codebook) {
                return Err(Exl3Error::Spec(format!("record {e}: W1 and W2 differ in more than their rate: {w1:?}, {w2:?}")));
            }
            lines.push(u32::try_from(line).map_err(|_| too_large())?);
            line += TrellisExpert::split_record_size(geom, w1, w2) / ALIGN_TILE;
        }
        lines.push(u32::try_from(line).map_err(|_| too_large())?);
        Ok(Directory { geom, specs: specs.to_vec(), lines })
    }

    /// The geometry all records share.
    pub fn geom(&self) -> ExpertGeom {
        self.geom
    }

    /// Records of the tensor.
    pub fn experts(&self) -> usize {
        self.specs.len()
    }

    /// The codes of `W1` and `W2` of record `e`.
    pub fn specs(&self, e: usize) -> (TrellisSpec, TrellisSpec) {
        self.specs[e]
    }

    /// The bytes of record `e` inside the tensor.
    pub fn range(&self, e: usize) -> Range<usize> {
        self.lines[e] as usize * ALIGN_TILE as usize..self.lines[e + 1] as usize * ALIGN_TILE as usize
    }

    /// Bytes of the whole tensor, directory included.
    pub fn tensor_bytes(&self) -> u64 {
        self.lines[self.experts()] as u64 * ALIGN_TILE
    }

    /// The directory as the tensor starts with it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(directory_bytes(self.experts()) as usize);
        for (line, (w1, w2)) in self.lines.iter().zip(&self.specs) {
            out.extend_from_slice(&line.to_le_bytes());
            out.extend_from_slice(&[w1.half_bits as u8, w2.half_bits as u8, w1.l_bits as u8, w1.codebook.id()]);
        }
        out.resize(directory_bytes(self.experts()) as usize, 0);
        out
    }

    /// Reads the directory of `experts` records from the start of a tensor.
    pub fn read(tensor: &[u8], experts: usize, geom: ExpertGeom) -> Result<Self, Exl3Error> {
        // `experts` is what a descriptor claims: compare before multiplying by it.
        let size = if experts <= tensor.len() / ENTRY_BYTES { directory_bytes(experts) as usize } else { usize::MAX };
        let Some(stored) = tensor.get(..size) else {
            return Err(Exl3Error::Record(format!("{} bytes do not hold the directory of {experts} records", tensor.len())));
        };
        let entry = |(e, b): (usize, &[u8])| {
            let code = Codebook::from_id(b[7]).ok_or_else(|| Exl3Error::Record(format!("record {e}: {} is not the id of a code", b[7])))?;
            let spec = |h: u8| TrellisSpec::new(b[6] as u32, h as u32, SEQ, code).map_err(|err| err.within(&format!("record {e}")));
            Ok((spec(b[4])?, spec(b[5])?))
        };
        let specs: Vec<_> = stored.chunks_exact(ENTRY_BYTES).take(experts).enumerate().map(entry).collect::<Result<_, Exl3Error>>()?;
        let directory = Directory::new(geom, &specs)?;
        // The rates decide where the records are and the padding is zero, so the rest is a comparison.
        match directory.to_bytes().iter().zip(stored).position(|(want, got)| want != got) {
            Some(at) if at / ENTRY_BYTES < experts => {
                Err(Exl3Error::Record(format!("record {}: the directory does not say where its rates put it", at / ENTRY_BYTES)))
            }
            Some(_) => Err(Exl3Error::Record("the padding after the directory is not zero".into())),
            None => Ok(directory),
        }
    }

    /// The descriptor of the tensor. Whoever places it in a file sets `offset`, `section_index` and `crc32c`.
    ///
    /// `aux` is the sign mask of the input rotation, as in `W25Q2`. `stride_bytes` and `sub_offsets` are zero: the
    /// records have no common size and no common planes, the directory has both.
    pub fn descriptor(&self, name: &str, layer: u16) -> TensorDesc {
        TensorDesc {
            name: name.to_string(),
            role: TensorRole::MoeExperts as u16,
            layer,
            format: FORMAT_ID,
            section_index: 0,
            rank: 3,
            offset: 0,
            bytes: self.tensor_bytes(),
            shape: [self.experts() as u32, self.geom.n_mid as u32, self.geom.k_lat as u32, 0],
            group: SUB as u32,
            tile_rows: 0,
            stride_bytes: 0,
            sub_offsets: [0; 4],
            aux: W25_SIGN_MASK,
            crc32c: 0,
            flags: 0,
        }
    }
}

/// The tensor of `experts`, each at the rates it was quantized with, and its directory. What it writes, [`TrellisTensor`] reads:
/// it refuses an expert whose planes do not fit together ([`TrellisExpert::check`]).
pub fn write_tensor(geom: ExpertGeom, experts: &[TrellisExpert]) -> Result<(Directory, Vec<u8>), Exl3Error> {
    let (n, k) = (geom.n_mid, geom.k_lat);
    if let Some(e) = experts.iter().position(|x| (x.w1.rows, x.w1.cols, x.w2.rows, x.w2.cols) != (n, k, k, n)) {
        return Err(Exl3Error::Shape(format!("routed expert {e} is not one of [{n}, {k}]")));
    }
    let specs: Vec<_> = experts.iter().map(|x| (x.w1.spec, x.w2.spec)).collect();
    let directory = Directory::new(geom, &specs)?;
    for (e, expert) in experts.iter().enumerate() {
        expert.check().map_err(|err| err.within(&format!("routed expert {e}")))?;
    }
    let mut out = directory.to_bytes();
    out.reserve_exact(directory.tensor_bytes() as usize - out.len());
    experts.iter().for_each(|expert| expert.write(&mut out));
    Ok((directory, out))
}

/// A tensor whose descriptor and directory have been checked.
#[derive(Debug, Clone)]
pub struct TrellisTensor<'a> {
    directory: Directory,
    bytes: &'a [u8],
}

impl<'a> TrellisTensor<'a> {
    /// Checks `desc` and the directory at the start of `bytes`, the bytes of the tensor. Reads no record:
    /// that is [`Self::verify`].
    pub fn open(desc: &TensorDesc, bytes: &'a [u8]) -> Result<Self, Exl3Error> {
        let bad = |what: String| Exl3Error::Record(format!("{}: {what}", desc.name));
        if desc.format != FORMAT_ID || desc.rank != 3 {
            return Err(bad(format!("format {} of rank {} is not TRELLIS_T16", desc.format, desc.rank)));
        }
        if desc.bytes != bytes.len() as u64 {
            return Err(bad(format!("{} of {} bytes", bytes.len(), desc.bytes)));
        }
        let geom = ExpertGeom { n_mid: desc.shape[1] as usize, k_lat: desc.shape[2] as usize };
        let directory = Directory::read(bytes, desc.shape[0] as usize, geom).map_err(|e| e.within(&desc.name))?;
        let fields = |d: &TensorDesc| {
            [
                ("role", d.role as u64),
                ("bytes", d.bytes),
                ("shape[3]", d.shape[3] as u64),
                ("group", d.group as u64),
                ("tile_rows", d.tile_rows as u64),
                ("stride_bytes", d.stride_bytes),
                ("sub_offsets[0]", d.sub_offsets[0]),
                ("sub_offsets[1]", d.sub_offsets[1]),
                ("sub_offsets[2]", d.sub_offsets[2]),
                ("sub_offsets[3]", d.sub_offsets[3]),
                ("aux", d.aux),
                ("flags", d.flags as u64),
            ]
        };
        let want = fields(&directory.descriptor(&desc.name, desc.layer));
        match fields(desc).into_iter().zip(want).find(|(got, want)| got != want) {
            Some(((field, got), (_, want))) => Err(bad(format!("{field} is {got:#x}, the directory implies {want:#x}"))),
            None => Ok(TrellisTensor { directory, bytes }),
        }
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    /// The bytes of record `e`, as a kernel reads them. Panics if the tensor has no such record.
    pub fn record(&self, e: usize) -> &'a [u8] {
        &self.bytes[self.directory.range(e)]
    }

    /// Routed expert `e`; an error if the tensor has no such record, or one with a scale that is negative or not finite.
    pub fn expert(&self, e: usize) -> Result<TrellisExpert, Exl3Error> {
        if e >= self.directory.experts() {
            return Err(Exl3Error::Record(format!("record {e} of a tensor of {}", self.directory.experts())));
        }
        let (w1, w2) = self.directory.specs(e);
        TrellisExpert::from_split_record(self.record(e), self.directory.geom, w1, w2).map_err(|err| err.within(&format!("record {e}")))
    }

    /// Checks every record as [`Self::expert`] does; the error is that of the first bad one. A changed bit stream is
    /// still a bit stream: only the checksum of the tensor finds that, and this reads the scales alone.
    pub fn verify(&self) -> Result<(), Exl3Error> {
        let error = |e: usize| {
            let (w1, w2) = self.directory.specs(e);
            TrellisExpert::check_split_record(self.record(e), self.directory.geom, &w1, &w2).err().map(|err| err.within(&format!("record {e}")))
        };
        (0..self.directory.experts()).into_par_iter().find_map_first(error).map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{artifact_bytes, EXPERT};
    use crate::recipe::{expert_mb_at, hybrid_ladder, Granularity, RateOption, Recipe, RecipeProblem, RouteModel, EXPERTS, MOE_BLOCKS};
    use crate::synth::{trellis_expert, uniform_at};
    use sparkplug_core::layouts::up;

    const SMALL: ExpertGeom = ExpertGeom { n_mid: 128, k_lat: 64 };

    fn spec(l: u32, h: u32) -> TrellisSpec {
        TrellisSpec::new(l, h, SEQ, Codebook::Inst3).unwrap()
    }

    fn pair(l: u32, w1: u32, w2: u32) -> (TrellisSpec, TrellisSpec) {
        (spec(l, w1), spec(l, w2))
    }

    /// Three small experts of three sizes and two state widths, as a tensor.
    fn tensor() -> (TensorDesc, Vec<u8>, Vec<TrellisExpert>) {
        let specs = [pair(16, 3, 4), pair(14, 7, 7), pair(16, 8, 8)];
        let experts: Vec<_> = specs.iter().enumerate().map(|(e, &(w1, w2))| trellis_expert(e as u64, SMALL, w1, w2)).collect();
        let (directory, bytes) = write_tensor(SMALL, &experts).unwrap();
        (directory.descriptor("blk.3.moe.experts", 3), bytes, experts)
    }

    #[test]
    fn the_directory_is_pinned() {
        // 1.75 bits at 16 state bits, then 2.0 bits at 14. The directory is line 0, a record of 1.75 bits is
        // 1,435,136 B = 11,212 lines.
        let d = Directory::new(EXPERT, &[pair(16, 3, 4), pair(14, 4, 4)]).unwrap();
        let bytes = d.to_bytes();
        assert_eq!(bytes[..16], [0x01, 0, 0, 0, 3, 4, 16, 1, 0xCD, 0x2B, 0, 0, 4, 4, 14, 1]);
        assert!(bytes.len() == 128 && bytes[16..].iter().all(|&b| b == 0));
        assert_eq!((d.range(0), d.range(1)), (128..1_435_264, 1_435_264..3_067_008));
        assert_eq!((d.experts(), d.tensor_bytes(), d.geom()), (2, 3_067_008, EXPERT));
        let desc = d.descriptor("blk.3.moe.experts", 3);
        assert_eq!((desc.format, desc.role, desc.dims(), desc.bytes), (26, 0x57, &[2, 4096, 768][..], 3_067_008));
        assert_eq!((desc.group, desc.stride_bytes, desc.aux), (16, 0, 0x8777_7888_7888_7888));
    }

    #[test]
    fn a_tensor_comes_back_as_it_was_written() {
        let (desc, bytes, experts) = tensor();
        let t = TrellisTensor::open(&desc, &bytes).unwrap();
        t.verify().unwrap();
        assert_eq!(t.directory().experts(), 3);
        for (e, x) in experts.iter().enumerate() {
            assert_eq!(&t.expert(e).unwrap(), x);
            assert_eq!(t.record(e), x.to_record());
            assert_eq!(t.directory().specs(e), (x.w1.spec, x.w2.spec));
        }
        let (d, again) = write_tensor(SMALL, &experts).unwrap();
        assert!(&d == t.directory() && again == bytes);
    }

    /// The plan of a hybrid recipe and the tensors that store it agree to the byte.
    #[test]
    fn the_tensors_of_a_recipe_hold_the_bytes_it_was_solved_for() {
        const SECTION: u64 = 2 * 1024 * 1024;
        let problem = RecipeProblem { granularity: Granularity::Expert, routes: RouteModel::zipf(1.0), ..RecipeProblem::new(hybrid_ladder(7, 16).unwrap()) };
        let hybrid = problem.solve_artifact(artifact_bytes(RateOption::trellis(4, 4).unwrap().record_bytes)).unwrap().recipe;
        let by_block = RecipeProblem::new(hybrid_ladder(7, 16).unwrap()).solve(expert_mb_at(7.5)).unwrap().recipe;
        for recipe in [&hybrid, &by_block] {
            let (mut records, mut streamed) = (0u64, 0f64);
            for b in 0..MOE_BLOCKS.len() {
                let d = Directory::new(EXPERT, &recipe.block_specs(b, 14, Codebook::Inst3).unwrap()).unwrap();
                assert_eq!((d.experts(), d.range(0).start), (EXPERTS, 4096), "the directory of a MoE block is one page");
                assert!((1..EXPERTS).all(|e| d.range(e - 1).end == d.range(e).start));
                records += d.tensor_bytes() - 4096;
                streamed += (0..EXPERTS).map(|e| problem.routes.step_probability[e] * d.range(e).len() as f64).sum::<f64>();
            }
            assert_eq!(records, recipe.artifact_bytes() - artifact_bytes(0));
            assert!((streamed / 1e6 - recipe.expert_mb(&problem.routes)).abs() < 1e-6, "{streamed} bytes per step");
        }
        let rates: std::collections::HashSet<_> = hybrid.block_specs(0, 14, Codebook::Inst3).unwrap().into_iter().collect();
        assert!(rates.len() > 1, "a rate per expert: one block holds records of several sizes");
        // One rate: an EXPERTS section is padded to 2 MiB, and the directory fits into what was padding at every rate.
        for h in 4..=8 {
            let d = Directory::new(EXPERT, &[pair(16, h, h); EXPERTS]).unwrap();
            let bare = d.tensor_bytes() - 4096;
            assert_eq!((up(bare, SECTION) - bare, up(d.tensor_bytes(), SECTION)), (1_310_720, up(bare, SECTION)), "h {h}");
        }
        let w25 = Recipe::uniform(RateOption::w25());
        assert!(matches!(w25.block_specs(0, 14, Codebook::Inst3), Err(Exl3Error::Spec(_))));
    }

    #[test]
    fn a_record_can_be_encoded_again_in_place() {
        let (desc, mut bytes, experts) = tensor();
        // Record 1 is at 14 state bits. The same rates at 16 have the same bytes; one byte of the directory changes.
        let wide = trellis_expert(77, SMALL, spec(16, 7), spec(16, 7));
        let old = Directory::read(&bytes, 3, SMALL).unwrap();
        bytes[old.range(1)].copy_from_slice(&wide.to_record());
        bytes[ENTRY_BYTES + 6] = 16;
        let t = TrellisTensor::open(&desc, &bytes).unwrap();
        t.verify().unwrap();
        assert_eq!((0..3).map(|e| t.expert(e).unwrap()).collect::<Vec<_>>(), [experts[0].clone(), wide, experts[2].clone()]);
    }

    #[test]
    fn a_changed_directory_is_refused() {
        let (desc, bytes, _) = tensor();
        for bit in 0..8 * directory_bytes(3) as usize {
            let mut bad = bytes.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            let state_width = bit / 8 < 3 * ENTRY_BYTES && bit / 8 % ENTRY_BYTES == 6;
            match TrellisTensor::open(&desc, &bad) {
                Err(e) => assert!(e.to_string().contains("blk.3.moe.experts"), "{e}"),
                // The checksum of the tensor has to find this one: 14 state bits with the lowest bit flipped are 15.
                Ok(_) => assert!(state_width, "bit {bit} of the directory"),
            }
        }
        let mut bad = bytes.clone();
        bad[ENTRY_BYTES + 4] = 1;
        let e = TrellisTensor::open(&desc, &bad).unwrap_err();
        assert_eq!(e, Exl3Error::Record("blk.3.moe.experts: record 1: rate of 1 half-bits is outside 2..=16".into()), "where and what");
        // Zeroed pages, a directory cut short, and one of no records.
        assert!(matches!(Directory::read(&[0; 4096], 512, EXPERT), Err(Exl3Error::Record(_))));
        assert!(matches!(Directory::read(&bytes[..127], 3, SMALL), Err(Exl3Error::Record(_))));
        assert!(matches!(Directory::read(&bytes, usize::MAX, SMALL), Err(Exl3Error::Record(_))));
        assert!(matches!(Directory::read(&bytes, 0, SMALL), Err(Exl3Error::Shape(_))));
    }

    #[test]
    fn a_descriptor_that_is_not_the_directorys_is_refused() {
        let (desc, bytes, _) = tensor();
        type Mutation = (&'static str, fn(&mut TensorDesc));
        let mutations: [Mutation; 12] = [
            ("role: these are routed experts", |d| d.role = TensorRole::MoeSharedW1 as u16),
            ("format", |d| d.format = 18),
            ("rank", |d| d.rank = 2),
            ("bytes", |d| d.bytes += 128),
            ("experts", |d| d.shape[0] = 2),
            ("n_mid", |d| d.shape[1] = 192),
            ("k_lat", |d| d.shape[2] = 32),
            ("group", |d| d.group = 64),
            ("stride_bytes", |d| d.stride_bytes = 128),
            ("sub_offsets", |d| d.sub_offsets[2] = 128),
            ("aux", |d| d.aux = 0),
            ("flags: a trellis is not lossless", |d| d.flags = 1),
        ];
        for (what, mutate) in mutations {
            let mut bad = desc.clone();
            mutate(&mut bad);
            assert!(matches!(TrellisTensor::open(&bad, &bytes), Err(Exl3Error::Record(_))), "{what}");
        }
        assert!(TrellisTensor::open(&desc, &bytes[..bytes.len() - 128]).is_err());
        // Where the tensor lies in its file is not the format's business.
        let placed = TensorDesc { offset: 1 << 30, section_index: 9, crc32c: 7, layer: 40, ..desc };
        assert!(TrellisTensor::open(&placed, &bytes).is_ok());
    }

    #[test]
    fn a_scale_no_encoder_writes_is_found_in_its_record() {
        let (desc, bytes, _) = tensor();
        let start = TrellisTensor::open(&desc, &bytes).unwrap().directory().range(1).start;
        // W1 of record 1: 32 bit streams of 112 bytes, then 32 sub-tile scales.
        for (at, value, what) in
            [(3584, 0x7E00u16, "sub-tile scale 0 is NaN"), (3584 + 128 + 6, 0xB800, "row scale 3 is -0.5"), (3584 + 2, 0x7C00, "scale 1 is inf")]
        {
            let mut bad = bytes.clone();
            bad[start + at..start + at + 2].copy_from_slice(&value.to_le_bytes());
            let t = TrellisTensor::open(&desc, &bad).expect("the directory is intact");
            let e = t.verify().unwrap_err().to_string();
            assert!(e.contains("record 1") && e.contains(what), "{e}");
            assert!(t.expert(0).is_ok() && t.expert(1).is_err() && t.expert(2).is_ok());
        }
        // Behind the 64 bytes of sub-tile scales comes padding.
        let mut bad = bytes.clone();
        bad[start + 3584 + 64] = 1;
        assert!(TrellisTensor::open(&desc, &bad).unwrap().verify().unwrap_err().to_string().contains("padding"));
        // A bit of a bit stream is another weight, not an error.
        let mut other = bytes.clone();
        other[start] ^= 1;
        TrellisTensor::open(&desc, &other).unwrap().verify().unwrap();
    }

    #[test]
    fn a_record_the_tensor_does_not_have_is_an_error() {
        let (desc, bytes, _) = tensor();
        let t = TrellisTensor::open(&desc, &bytes).unwrap();
        for e in [3, 4, usize::MAX] {
            assert_eq!(t.expert(e), Err(Exl3Error::Record(format!("record {e} of a tensor of 3"))));
        }
    }

    /// `verify` does not copy the records, but it says about each what reading it says.
    #[test]
    fn verifying_a_tensor_finds_what_reading_its_records_finds() {
        let (desc, bytes, _) = tensor();
        let records = TrellisTensor::open(&desc, &bytes).unwrap().directory().clone();
        let (mut good, mut bad) = (0, 0);
        for turn in 0..400 {
            let draw = |i: u64, n: usize| (uniform_at(turn, 40, i) as f64 * n as f64) as usize;
            let mut damaged = bytes.clone();
            for i in 0..1 + draw(0, 3) as u64 {
                // Anywhere in a record, or among the scales and the padding it ends with.
                let record = records.range(draw(10 + i, 3));
                let at = record.end - 1 - draw(20 + i, if draw(30 + i, 2) == 0 { record.len() } else { 256 });
                damaged[at] = draw(40 + i, 256) as u8;
            }
            let t = TrellisTensor::open(&desc, &damaged).expect("the directory is intact");
            let first = (0..3).find_map(|e| t.expert(e).err());
            match t.verify() {
                Ok(()) => good += 1,
                Err(_) => bad += 1,
            }
            assert_eq!(t.verify().err(), first, "turn {turn}");
        }
        assert!(good > 50 && bad > 50, "{good} harmless changes, {bad} others");
    }

    /// Planes too long or too short were cut or padded into their places, and `write_tensor` returned `Ok`.
    #[test]
    fn an_expert_that_cannot_be_read_back_is_not_written() {
        let (_, _, experts) = tensor();
        type Mutation = (&'static str, fn(&mut TrellisExpert));
        let mutations: [Mutation; 6] = [
            ("a short plane of bit streams", |x| x.w1.streams.truncate(100)),
            ("a long one", |x| x.w2.streams.extend([7; 4096])),
            ("a row scale too few", |x| x.w1.row_scales.truncate(127)),
            ("a sub-tile scale too many", |x| x.w2.sub_scales.push(1)),
            ("an infinite scale", |x| x.w1.sub_scales[0] = 0x7C00),
            ("a negative scale", |x| x.w2.row_scales[7] = 0x8001),
        ];
        for (what, mutate) in mutations {
            let mut bad = experts.clone();
            mutate(&mut bad[1]);
            let e = write_tensor(SMALL, &bad).unwrap_err().to_string();
            assert!(e.contains("routed expert 1"), "{what}: {e}");
        }
    }

    /// The entries of 2^61 records have 2^64 bytes: that was a panic in a debug build and a directory of no bytes in any other.
    #[test]
    fn a_directory_too_large_to_count_is_not_a_small_one() {
        assert_eq!([0, 1, 16, 17, 512].map(directory_bytes), [0, 128, 128, 256, 4096]);
        assert_eq!([(1 << 61) - 16, (1 << 61) - 15, 1 << 61, usize::MAX].map(directory_bytes), [u64::MAX - 127, u64::MAX, u64::MAX, u64::MAX]);
        let (_, bytes, _) = tensor();
        for experts in [1 << 61, (1 << 61) + 3, usize::MAX] {
            assert_eq!(
                Directory::read(&bytes, experts, SMALL),
                Err(Exl3Error::Record(format!("{} bytes do not hold the directory of {experts} records", bytes.len())))
            );
        }
    }

    #[test]
    fn records_a_directory_cannot_describe_are_refused() {
        let refused = |geom: ExpertGeom, specs: &[(TrellisSpec, TrellisSpec)]| Directory::new(geom, specs).unwrap_err();
        assert!(matches!(refused(SMALL, &[]), Exl3Error::Shape(_)));
        assert!(matches!(refused(ExpertGeom { n_mid: 128, k_lat: 32 }, &[pair(16, 4, 4)]), Exl3Error::Shape(_)), "half a rotation block");
        assert!(matches!(refused(SMALL, &[(spec(16, 4), spec(14, 4))]), Exl3Error::Spec(_)), "two state widths");
        let mad = TrellisSpec::new(16, 4, SEQ, Codebook::Mad1).unwrap();
        assert!(matches!(refused(SMALL, &[(spec(16, 4), mad)]), Exl3Error::Spec(_)), "two codes");
        let short = TrellisSpec::new(16, 4, 64, Codebook::Inst3).unwrap();
        assert!(matches!(refused(SMALL, &[(short, short)]), Exl3Error::Spec(_)), "not a sub-tile");
        let no_code = TrellisSpec { half_bits: 260, ..spec(16, 4) };
        assert!(matches!(refused(SMALL, &[(no_code, no_code)]), Exl3Error::Spec(_)), "a rate that is no byte");
        // 2^32 lines are 512 GiB: the largest geometry a record can have, one that is larger, one that overflows.
        let huge = |n_mid: usize, k_lat: usize| ExpertGeom { n_mid, k_lat };
        assert!(Directory::new(huge(1 << 20, 1 << 18), &[pair(16, 4, 4)]).is_ok());
        assert!(matches!(refused(huge(1 << 20, 1 << 18), &[pair(16, 4, 4); 4]), Exl3Error::Shape(_)));
        assert!(matches!(refused(huge(1 << 22, 1 << 22), &[pair(16, 4, 4)]), Exl3Error::Shape(_)));
        assert!(matches!(refused(huge(usize::MAX - 63, 64), &[pair(16, 4, 4)]), Exl3Error::Shape(_)));
        assert!(matches!(refused(huge(1 << 32, 64), &[pair(16, 4, 4)]), Exl3Error::Shape(_)), "2^32 rows are 0 in a descriptor");
        // Experts of another shape than the tensor's.
        let x = trellis_expert(1, SMALL, spec(16, 4), spec(16, 4));
        assert!(matches!(write_tensor(huge(64, 128), &[x]), Err(Exl3Error::Shape(_))));
    }
}

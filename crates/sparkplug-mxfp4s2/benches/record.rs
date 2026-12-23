//! What the codec costs on the host: `cargo bench -p sparkplug-mxfp4s2`. A CPU benchmark, nothing here touches a
//! device. The records are of the real geometry, with random codes and two rows in a hundred too wide to be packed.
//!
//! Each line is the median and the best of the timings, in microseconds per record. Pin it to one core (`taskset -c N`).
//! Two builds are compared by turns: `record-<hash>` in the target directory is the program.
//!
//! A decoded expert is 25 MB, and pages that the system has yet to hand out cost more than decoding into them does. With
//! `MALLOC_MMAP_THRESHOLD_=131072` in the environment every buffer is made of such pages. With
//! `MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=1073741824` glibc keeps the ones it has. With neither it
//! depends on what was freed before.
use std::hint::black_box;
use std::time::{Duration, Instant};

use sparkplug_core::layouts::{mxfp4_expert_decode, ExpertGeom};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_format::checksum::crc32c;
use sparkplug_format::fixture::Rng;
use sparkplug_format::image::desc;
use sparkplug_mxfp4s2::record::{decode_exponents, encode_record, s2_region};
use sparkplug_mxfp4s2::scales::{pack_w1_row, pack_w2_row};
use sparkplug_mxfp4s2::{expert_decode, to_mxfp4, transcode, verify_record, Layout, S2Tensor};

const REAL: ExpertGeom = ExpertGeom { n_mid: 4096, k_lat: 768 };
/// Records of the tensor in the lines that take a whole one.
const EXPERTS: usize = 4;
/// How long a line is timed for, and how many times at least.
const LONG: Duration = Duration::from_millis(1200);
const LEAST: usize = 9;

/// Times `f`, which works on `records` records, and prints a line. What it returns is dropped outside the time.
fn line<T>(name: &str, records: usize, mut f: impl FnMut() -> T) {
    let (begin, mut us) = (Instant::now(), Vec::new());
    while us.len() < LEAST || begin.elapsed() < LONG {
        let start = Instant::now();
        let out = black_box(f());
        us.push(start.elapsed().as_nanos() as f64 / 1e3 / records as f64);
        drop(out);
    }
    us.sort_by(f64::total_cmp);
    println!("{name:<44} {:>10.2} {:>10.2} {:>7}", us[us.len() / 2], us[0], us.len());
}

fn mxfp4(rng: &mut Rng) -> Vec<u8> {
    let mut record = Vec::new();
    for (rows, blocks) in [(REAL.n_mid, REAL.k_lat / 32), (REAL.k_lat, REAL.n_mid / 32)] {
        record.extend((0..2 * rows * blocks).flat_map(|_| rng.next_u64().to_le_bytes()));
        for _ in 0..rows {
            let (least, span) = (116 + rng.next_u64() % 10, if rng.uniform() < 0.02 { 9 } else { 4 });
            record.extend((0..blocks).map(|_| (least + rng.next_u64() % span) as u8));
        }
    }
    record
}

fn mxfp4_desc(experts: usize) -> TensorDesc {
    let (planes, size) = REAL.mxfp4_sub_offsets();
    let shape = [experts as u32, REAL.n_mid as u32, REAL.k_lat as u32];
    let mut d = desc("blk.3.moe.experts", TensorRole::MoeExperts as u16, 3, TensorFormat::Mxfp4 as u16, &shape, experts as u64 * size);
    (d.stride_bytes, d.sub_offsets, d.group) = (size, planes, 32);
    d
}

fn main() {
    let (mut rng, lay) = (Rng::new(22), Layout::new(REAL));
    let records: Vec<Vec<u8>> = (0..EXPERTS).map(|_| mxfp4(&mut rng)).collect();
    let (src, plain, from) = (&records[0], records.concat(), mxfp4_desc(EXPERTS));
    let (to, packed, stats) = transcode(&from, &plain).unwrap();
    let rec = &packed[..lay.record_bytes as usize];
    let [_, s1, w2, s2] = lay.sub_offsets.map(|v| v as usize);

    println!("{:.1}% of the rows are packed", 100.0 * stats.packed_fraction());
    println!("{:<44} {:>10} {:>10} {:>7}", "microseconds per record", "median", "best", "times");
    line("pack_w1_row, 4096 rows", 1, || src[s1..w2].chunks_exact(24).fold(0, |x, row| x ^ pack_w1_row(row)));
    line("pack_w2_row, 768 rows", 1, || src[s2..].chunks_exact(128).fold(0, |x, row| x ^ pack_w2_row(black_box(row)).1[7]));
    line("s2_region", 1, || s2_region(&lay, src).unwrap());
    line("encode_record, into a new buffer", 1, || {
        let mut out = Vec::new();
        encode_record(&lay, src, &mut out).unwrap();
        out
    });
    let mut out = Vec::with_capacity(rec.len());
    line("encode_record, into a buffer that is there", 1, || {
        out.clear();
        encode_record(&lay, src, &mut out).unwrap()
    });
    line("verify_record", 1, || verify_record(&lay, rec).unwrap());
    line("decode_exponents", 1, || decode_exponents(&lay, rec));
    line("expert_decode", 1, || expert_decode(&lay, rec));
    line("transcode", EXPERTS, || transcode(&from, &plain).unwrap());
    line("to_mxfp4", EXPERTS, || to_mxfp4(&to, &packed).unwrap());
    let (sealed, sealed_s2) = (TensorDesc { crc32c: crc32c(&plain), ..from.clone() }, TensorDesc { crc32c: crc32c(&packed), ..to.clone() });
    line("transcode, of a tensor with a checksum", EXPERTS, || transcode(&sealed, &plain).unwrap());
    line("to_mxfp4, of a tensor with a checksum", EXPERTS, || to_mxfp4(&sealed_s2, &packed).unwrap());
    line("S2Tensor::verify", EXPERTS, || S2Tensor::open(&to, &packed).unwrap().verify().unwrap());
    line("S2Tensor::expert", 1, || S2Tensor::open(&to, &packed).unwrap().expert(1).unwrap());
    // What the numbers above are to be held against.
    line("a copy of the record", 1, || rec.to_vec());
    line("sparkplug-core's mxfp4_expert_decode", 1, || mxfp4_expert_decode(src, REAL));
}

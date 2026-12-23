//! ADR-013's own packing (`crates/sparkplug-mxfp4s2/src/scales.rs`, copied here by proto.py)
//! over the rows s2_exhaustive wrote: words, bases and delta bytes must be the ones k08_s2.cuh made.
#[path = "scales.rs"]
#[allow(dead_code)]
mod scales;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (rows, packed) = (std::fs::read(&args[1]).unwrap(), std::fs::read(&args[2]).unwrap());
    let (mut n, mut far) = (0, 0);
    for (r, p) in rows.chunks_exact(24 + 128).zip(packed.chunks_exact(8 + 1 + 32)) {
        let word = scales::pack_w1_row(&r[..24]);
        let (base, deltas) = scales::pack_w2_row(&r[24..]);
        assert_eq!(p[..8], word.to_le_bytes(), "W1 row {n}");
        assert_eq!((p[8], &p[9..]), (base, &deltas[..]), "W2 row {n}");
        far += scales::w1_is_fallback(word) as u32 + (base == scales::W2_FALLBACK) as u32;
        n += 1;
    }
    assert_eq!((rows.len(), packed.len()), (n * 152, n * 41), "a file is cut short");
    assert!(n > 0, "no rows: nothing was compared");
    println!("ok  {n} rows of each matrix, {far} of them far: byte for byte what ADR-013's code packs");
}

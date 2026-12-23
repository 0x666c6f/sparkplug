//! Prints GOLDEN of test_trunk.py: what `sparkplug_eagle3::load` reads of the trunk in a tiny artifact that the crate's
//! own fixture builds, as the size and the FNV-1a 64 of the values. The artifact is written to the file that is named,
//! and trunk.py has to read the same values from it, bit for bit.
//!
//! To run it, copy it to `crates/sparkplug-eagle3/examples/`, then
//! `cargo run -p sparkplug-eagle3 --example golden_trunk -- FILE.splug`, and then
//! `E3_GOLDEN_SPLUG=FILE.splug python3 -m unittest test_trunk` holds the loader against these values.

use std::path::PathBuf;

use sparkplug_core::ids::ArchId;
use sparkplug_eagle3::forward::Mat;
use sparkplug_eagle3::{fixture, load};
use sparkplug_format::MemStore;

const SEED: u64 = 913;

fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

fn of_f32(values: &[f32]) -> u64 {
    fnv(values.iter().flat_map(|v| v.to_le_bytes()))
}

fn main() {
    let path = PathBuf::from(std::env::args().nth(1).expect("the file to write the artifact to"));
    let a = fixture::tiny();
    let bytes = fixture::base_artifact(&a, ArchId::TINY_FIXTURE, SEED);
    std::fs::write(&path, &bytes).expect("the artifact is written");
    let w = load(&MemStore::from_bytes(&bytes).expect("an artifact"), &a).expect("a drafter");

    println!("GOLDEN file {} {:016x}", bytes.len(), fnv(bytes.iter().copied()));
    println!("GOLDEN embed {} {:016x}", w.embed.len(), of_f32(&w.embed));
    // The values that the engine multiplies with: q * scale of each group, as GroupMatrix::dense has them.
    let (head, stored) = match &w.head {
        Mat::Dense { w, .. } => (w.clone(), "dense"),
        Mat::Group(g) => (g.dense(), "in groups"),
    };
    println!("GOLDEN lm_head {} {:016x} ({stored})", head.len(), of_f32(&head));
    let ids = w.head_ids.expect("a shortlist");
    println!("GOLDEN head_ids {} {:016x}", ids.len(), fnv(ids.iter().flat_map(|v| v.to_le_bytes())));
    println!("GOLDEN router_bias {} {:016x}", w.block.router_bias.len(), of_f32(&w.block.router_bias));
    let w1: Vec<f32> = w.block.experts.iter().flat_map(|e| e.w1.iter().copied()).collect();
    let w2: Vec<f32> = w.block.experts.iter().flat_map(|e| e.w2.iter().copied()).collect();
    println!("GOLDEN expert_w1 {} {:016x}", w1.len(), of_f32(&w1));
    println!("GOLDEN expert_w2 {} {:016x}", w2.len(), of_f32(&w2));
}

//! What `verify` refuses in a file whose checksums all agree (WEIGHT_FORMAT.md §8.2 step 5): what a
//! converter with a bug would write. CPU only, tiny fixture.
use std::path::{Path, PathBuf};

use sparkplug_core::RecipeId;
use sparkplug_format::fixture::{self, Unsealed};
use sparkplug_format::{verify, FormatError};

fn build(dir: &Path, recipe: RecipeId) -> PathBuf {
    fixture::build_artifact(dir, 7, recipe).unwrap().1.output
}

/// `verify`, without sources, of a changed artifact.
fn check(dir: &Path, u: Unsealed) -> Result<(), FormatError> {
    let p = dir.join("changed.splug");
    std::fs::write(&p, u.seal()).unwrap();
    verify(&p, None).map(|_| ())
}

#[test]
fn sealing_an_unchanged_artifact_gives_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = build(dir.path(), RecipeId::MXFP4);
    assert!(Unsealed::read(&p).unwrap().seal() == std::fs::read(&p).unwrap());
}

/// P2-14: a stored value that is not finite, one case per storage format that can hold one.
#[test]
fn a_stored_value_that_is_not_finite_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // The W25 recipe has a tensor of every format.
    let good = Unsealed::read(&build(dir.path(), RecipeId::W25_INT4_MXFP8)).unwrap();
    check(dir.path(), good.clone()).unwrap();
    // The plane of the tensor's last tile or record that starts at `sub_offsets[plane]`.
    let last = |name: &str, plane: usize| {
        let t = good.clone().tensor(name).clone();
        (t.bytes - t.stride_bytes + t.sub_offsets[plane]) as usize
    };
    let nan = [0xFFu8, 0xFF];
    let cases: [(&str, usize, &[u8]); 9] = [
        ("final.norm", 2 * 66, &nan),
        ("blk.1.moe.router_biases", 0, &[0, 0, 0x80, 0x7F]),
        ("blk.0.mlp.w1", last("blk.0.mlp.w1", 1), &nan),
        ("blk.1.dsa.qkv_proj", last("blk.1.dsa.qkv_proj", 0), &nan[..1]),
        ("blk.1.dsa.qkv_proj", last("blk.1.dsa.qkv_proj", 1), &nan[..1]),
        ("blk.1.moe.experts", last("blk.1.moe.experts", 1), &nan),
        ("blk.1.moe.experts", last("blk.1.moe.experts", 3), &nan),
        ("mtp.moe.experts", last("mtp.moe.experts", 3), &nan[..1]),
        ("head.q2.params", 6, &nan),
    ];
    for (name, at, bad) in cases {
        let mut u = good.clone();
        u.data(name)[at..at + bad.len()].copy_from_slice(bad);
        let e = check(dir.path(), u).unwrap_err();
        let what = if name == "blk.1.moe.router_biases" { "inf" } else { "NaN" };
        assert_eq!(e, FormatError::Invalid(format!("{name}: non-finite values: 1, the first {what} at byte {at}")));
    }
}

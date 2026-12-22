//! Writes the source checkpoint of a test fixture, for the scripts that run a reference
//! implementation on it (`tests/data/*_ref.py`):
//!
//! ```text
//! cargo run -p sparkplug-format --example fixture_checkpoint -- muse 7 /tmp/ref
//! ```
//!
//! The fixtures: `muse`; `muse-int4`, its INT4 release, and `muse-int4-bf16`, the same weights in BF16;
//! `dflash` and `dflash-bf16`, the release's drafter in both forms; `qwen4` (its BF16 form) and `qwen4-fp8`.
use std::path::Path;

use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::fixture::{self, muse_packed};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, seed, dir] = args.as_slice() else {
        eprintln!("usage: fixture_checkpoint <muse|muse-int4|muse-int4-bf16|dflash|dflash-bf16|qwen4|qwen4-fp8> <seed> <directory>");
        std::process::exit(2);
    };
    let (seed, dir) = (seed.parse().expect("a seed"), Path::new(dir));
    let ck = match kind.as_str() {
        "muse" => fixture::muse::write_checkpoint(dir, seed, fixture::muse::Variant::default()),
        "muse-int4" => muse_packed::write_checkpoint(dir, seed, muse_packed::Favourites::Four, muse_packed::Form::Int4),
        "muse-int4-bf16" => muse_packed::write_checkpoint(dir, seed, muse_packed::Favourites::Four, muse_packed::Form::Bf16),
        "dflash" => muse_packed::write_drafter(dir, seed, muse_packed::Form::Int4),
        "dflash-bf16" => muse_packed::write_drafter(dir, seed, muse_packed::Form::Bf16),
        "qwen4" => fixture::qwen4::write_checkpoint(dir, seed, Form::Bf16),
        "qwen4-fp8" => fixture::qwen4::write_checkpoint(dir, seed, Form::Fp8),
        other => panic!("no fixture {other:?}"),
    };
    println!("{}", ck.expect("written").display());
}

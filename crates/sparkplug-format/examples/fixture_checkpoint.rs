//! Writes the source checkpoint of a test fixture, for the scripts that run a reference
//! implementation on it (`tests/data/*_ref.py`):
//!
//! ```text
//! cargo run -p sparkplug-format --example fixture_checkpoint -- muse 7 /tmp/ref
//! ```
//!
//! The fixtures: `muse`, `qwen4` (its BF16 form) and `qwen4-fp8`.
use std::path::Path;

use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::fixture;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, seed, dir] = args.as_slice() else {
        eprintln!("usage: fixture_checkpoint <muse|qwen4|qwen4-fp8> <seed> <directory>");
        std::process::exit(2);
    };
    let (seed, dir) = (seed.parse().expect("a seed"), Path::new(dir));
    let ck = match kind.as_str() {
        "muse" => fixture::muse::write_checkpoint(dir, seed, fixture::muse::Variant::default()),
        "qwen4" => fixture::qwen4::write_checkpoint(dir, seed, Form::Bf16),
        "qwen4-fp8" => fixture::qwen4::write_checkpoint(dir, seed, Form::Fp8),
        other => panic!("no fixture {other:?}"),
    };
    println!("{}", ck.expect("written").display());
}

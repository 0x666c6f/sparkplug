//! Writes the source checkpoint of a test fixture, for the scripts that run a reference
//! implementation on it (`tests/data/*_ref.py`):
//!
//! ```text
//! cargo run -p sparkplug-format --example fixture_checkpoint -- muse 7 /tmp/ref
//! ```
use std::path::Path;

use sparkplug_format::fixture;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, seed, dir] = args.as_slice() else {
        eprintln!("usage: fixture_checkpoint <muse> <seed> <directory>");
        std::process::exit(2);
    };
    let (seed, dir) = (seed.parse().expect("a seed"), Path::new(dir));
    let ck = match kind.as_str() {
        "muse" => fixture::muse::write_checkpoint(dir, seed, fixture::muse::Variant::default()),
        other => panic!("no fixture {other:?}"),
    };
    println!("{}", ck.expect("written").display());
}

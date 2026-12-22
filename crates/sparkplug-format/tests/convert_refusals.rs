//! What `convert` refuses, and what a refused conversion leaves behind (WEIGHT_FORMAT.md §8.2):
//! the output keeps its old content until the new artifact has verified. CPU only, tiny fixture.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::RecipeId;
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::{self, TinyPaths};
use sparkplug_format::{convert, ConvertOptions, ConvertReport, FormatError};

/// A tiny checkpoint a test may damage, and where its artifact goes.
struct Tiny {
    dir: tempfile::TempDir,
    paths: TinyPaths,
}

impl Tiny {
    fn new() -> Tiny {
        let dir = tempfile::tempdir().unwrap();
        let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
        Tiny { dir, paths }
    }

    fn output(&self) -> PathBuf {
        self.dir.path().join("out.splug")
    }

    /// The stock checkpoint's own experts (`mxfp4`) and the shortlist; no re-quantized file.
    fn options(&self) -> ConvertOptions {
        let mut o = ConvertOptions::new(&self.paths.checkpoint, self.output());
        o.recipe = RecipeId::MXFP4;
        o.shortlist = Some(self.paths.shortlist.clone());
        o.reproducible = true;
        o.threads = Some(2);
        o
    }

    fn convert(&self) -> Result<ConvertReport, FormatError> {
        convert(&self.options())
    }

    /// Overwrites bytes of a checkpoint tensor in place, from element `index` on.
    fn poke(&self, tensor: &str, index: u64, bytes: &[u8]) {
        let ck = Checkpoint::open(&self.paths.checkpoint).unwrap();
        let e = ck.entry(tensor).unwrap();
        let at = e.start + index * (e.len / e.elems());
        assert!(at + bytes.len() as u64 <= e.start + e.len, "{tensor}: outside the tensor");
        let shard = std::fs::OpenOptions::new().write(true).open(&ck.shards[e.shard].path).unwrap();
        shard.write_all_at(bytes, at).unwrap();
    }

    /// The files beside the checkpoint that look like an artifact, finished or not.
    fn artifacts(&self) -> Vec<String> {
        splugs(self.dir.path())
    }
}

fn splugs(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).filter(|n| n.contains(".splug")).collect();
    v.sort();
    v
}

/// P2-15: a conversion that fails while it writes leaves neither a new file under the output's
/// name nor its full-size temporary one, and with `--force` the artifact it was to replace stays.
#[test]
fn a_failed_conversion_leaves_the_output_as_it_was() {
    let t = Tiny::new();
    let good = t.convert().unwrap();
    assert!(good.verify.is_some(), "verified before it was given its name");
    let old = std::fs::read(t.output()).unwrap();

    // Found by a worker, once the temporary file exists.
    t.poke("layers.2.attention.wo.qscale_weight", 0, &3f32.to_le_bytes());
    let mut o = t.options();
    o.force = true;
    assert!(matches!(convert(&o), Err(FormatError::Inventory(m)) if m.contains("power of two")));
    assert_eq!(std::fs::read(t.output()).unwrap(), old);
    assert_eq!(t.artifacts(), ["out.splug"]);

    // Nothing to replace: nothing appears.
    std::fs::remove_file(t.output()).unwrap();
    assert!(t.convert().is_err());
    assert_eq!(t.artifacts(), Vec::<String>::new());
}

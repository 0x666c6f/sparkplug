//! What `convert` refuses, and what a refused conversion leaves behind (WEIGHT_FORMAT.md §8.2):
//! the output keeps its old content until the new artifact has verified. CPU only, tiny fixture.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::numerics::f32_to_bf16;
use sparkplug_core::RecipeId;
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::convert::{finish, stage};
use sparkplug_format::fixture::{self, TinyPaths};
use sparkplug_format::formats::w25::W25File;
use sparkplug_format::{convert, Artifact, ConvertOptions, ConvertReport, FormatError, VerifySources};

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

    /// Overwrites bytes of a checkpoint tensor in place, from element `index` on. Returns the old ones.
    fn poke(&self, tensor: &str, index: u64, bytes: &[u8]) -> Vec<u8> {
        let ck = Checkpoint::open(&self.paths.checkpoint).unwrap();
        let e = ck.entry(tensor).unwrap();
        let at = e.start + index * (e.len / e.elems());
        assert!(at + bytes.len() as u64 <= e.start + e.len, "{tensor}: outside the tensor");
        overwrite(&ck.shards[e.shard].path, at, bytes)
    }

    /// The files beside the checkpoint that look like an artifact, finished or not.
    fn artifacts(&self) -> Vec<String> {
        splugs(self.dir.path())
    }
}

/// Writes `bytes` at `at` of a file and returns what was there.
fn overwrite(path: &Path, at: u64, bytes: &[u8]) -> Vec<u8> {
    let f = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
    let mut old = vec![0u8; bytes.len()];
    f.read_exact_at(&mut old, at).unwrap();
    f.write_all_at(bytes, at).unwrap();
    old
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

/// P2-15, the last step: an artifact that was damaged on its way to the disk never has the output's name.
#[test]
fn an_artifact_that_does_not_verify_is_not_published() {
    let t = Tiny::new();
    t.convert().unwrap();
    let old = std::fs::read(t.output()).unwrap();
    // Without a shortlist the new artifact is another one.
    let mut o = t.options();
    (o.force, o.shortlist) = (true, None);
    let sources = VerifySources { checkpoint: Some(o.checkpoint.clone()), w25: None };

    let (staged, _) = stage(&o).unwrap();
    let at = Artifact::open(staged.path()).unwrap().0.by_name("embed.tok").unwrap().offset;
    let byte = overwrite(staged.path(), at, &[0])[0];
    overwrite(staged.path(), at, &[byte ^ 1]);
    assert_eq!(finish(staged, Some(&sources)).unwrap_err(), FormatError::Checksum("tensor embed.tok CRC32C".into()));
    assert_eq!(std::fs::read(t.output()).unwrap(), old);
    assert_eq!(t.artifacts(), ["out.splug"]);

    // Nor does one that nobody verified replace an artifact, and `convert` says so before it reads anything.
    let (staged, _) = stage(&o).unwrap();
    assert!(matches!(finish(staged, None), Err(FormatError::Io(m)) if m.contains("--no-verify")));
    let nowhere = ConvertOptions { verify: false, checkpoint: "/nonexistent".into(), ..o.clone() };
    assert!(matches!(convert(&nowhere), Err(FormatError::Io(m)) if m.contains("--no-verify")));
    assert_eq!(std::fs::read(t.output()).unwrap(), old);
    assert_eq!(t.artifacts(), ["out.splug"]);

    let (staged, _) = stage(&o).unwrap();
    assert_eq!(std::fs::read(t.output()).unwrap(), old, "untouched until the new artifact has verified");
    assert!(finish(staged, Some(&sources)).unwrap().is_some());
    assert_ne!(std::fs::read(t.output()).unwrap(), old);
    assert_eq!(t.artifacts(), ["out.splug"]);
}

/// P2-14: a NaN or an infinity in a checkpoint tensor stops the conversion and is named. One case for
/// each way the converter reads a tensor, and nothing is left behind by any of them.
#[test]
fn a_checkpoint_value_that_is_not_finite_is_refused_by_name() {
    let t = Tiny::new();
    let bf16 = |x: f32| f32_to_bf16(x).to_le_bytes().to_vec();
    let f32_ = |x: f32| x.to_le_bytes().to_vec();
    let cases = [
        // Stored as it is, in BF16 and in F32.
        ("layers.0.attention_norm.weight", 5, bf16(f32::NAN), "NaN at [5]"),
        ("layers.2.router_biases", 7, f32_(f32::INFINITY), "inf at [7]"),
        // INT4: one of four stacked matrices, and the head, which the screen and the draft head share.
        ("layers.0.attention.wv.weight", 100, bf16(f32::NEG_INFINITY), "-inf at [1, 36]"),
        ("output.weight", 300 * 64 + 9, bf16(f32::NAN), "NaN at [300, 9]"),
        // MXFP8: with the checkpoint's scales, those scales, and with scales computed here.
        ("layers.2.attention.wo.weight", 64, bf16(f32::INFINITY), "inf at [1, 0]"),
        ("layers.2.attention.wo.qscale_weight", 3, f32_(f32::NAN), "NaN at [1, 1]"),
        ("mtp_layers.0.routed_expert_up_proj.weight", 0, bf16(f32::NAN), "NaN at [0, 0]"),
        // MXFP4: the scale bytes of a packed expert.
        ("layers.2.experts.5.w2.weight_scale", 17, vec![0xFF], "NaN at [4, 1]"),
    ];
    for (tensor, index, bad, found) in cases {
        let good = t.poke(tensor, index, &bad);
        let e = t.convert().map(|_| ()).unwrap_err();
        assert!(matches!(&e, FormatError::Inventory(m) if m.starts_with(tensor) && m.ends_with(found)), "{tensor}: {e}");
        assert_eq!(t.artifacts(), Vec::<String>::new(), "{tensor}");
        t.poke(tensor, index, &good);
    }
    t.convert().expect("every value was put back");
}

/// P2-16: a checkpoint that was trained further and kept its old scales. Divided by 64, they stored most
/// of the weights at less than half their size.
#[test]
fn checkpoint_scales_that_do_not_fit_the_weights_are_refused() {
    let t = Tiny::new();
    let name = "layers.2.attention.wk.qscale_weight";
    let ck = Checkpoint::open(&t.paths.checkpoint).unwrap();
    let stale: Vec<u8> = ck.read_f32(name).unwrap().iter().flat_map(|s| (s / 64.0).to_le_bytes()).collect();
    let good = t.poke(name, 0, &stale);
    let e = t.convert().map(|_| ()).unwrap_err();
    assert!(matches!(&e, FormatError::Inventory(m) if m.starts_with("blk.1.dsa.qkv_proj: ") && m.contains("does not fit its weights")), "{e}");
    assert_eq!(t.artifacts(), Vec::<String>::new());
    t.poke(name, 0, &good);
    t.convert().expect("the scales were put back");
}

/// The scales of a W25 file do not come from the checkpoint. The converter looks at those too.
#[test]
fn a_w25_scale_that_is_not_finite_is_refused() {
    let t = Tiny::new();
    let mut o = t.options();
    (o.recipe, o.w25) = (RecipeId::W25_INT4_MXFP8, Some(t.paths.w25.clone()));
    let w = W25File::open(&t.paths.w25).unwrap();
    let (so, record) = w.header.geom().w25_sub_offsets();
    // The second scale of W1 in the record of expert 3.
    let at = 3 * record + so[1] + 2;
    overwrite(&t.paths.w25, w.entries[0].data_offset + w.header.table_bytes() + at, &[0x00, 0x7C]);
    let e = convert(&o).map(|_| ()).unwrap_err();
    assert_eq!(e, FormatError::Inventory(format!("blk.1.moe.experts as W25Q2: non-finite values: 1, the first inf at byte {at}")));
    assert_eq!(t.artifacts(), Vec::<String>::new());
}

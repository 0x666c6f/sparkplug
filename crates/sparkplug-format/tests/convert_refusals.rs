//! What `convert` refuses, and what a refused conversion leaves behind (WEIGHT_FORMAT.md §8.2):
//! the output keeps its old content until the new artifact has verified. CPU only, tiny fixture.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use sparkplug_core::RecipeId;
use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::convert::safetensors::{encode, Checkpoint};
use sparkplug_format::fixture::{self, muse, qwen4, TinyPaths};
use sparkplug_format::{convert, dry_run, verify, Artifact, ConvertOptions, ConvertReport, FormatError, VerifySources};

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

/// The steps and offsets of the head's 2-bit screen are FP16, which ends at 65,504. The head itself, whose scales are
/// BF16, holds the weight; without a look at the screen, only the verification found the infinities in it.
#[test]
fn a_head_that_its_screen_cannot_hold_is_refused() {
    let t = Tiny::new();
    let mut o = t.options();
    o.verify = false;
    // One that the narrowest of the ranges a screen is tried with still holds, and one that none does.
    for (weight, fits) in [(-65_536f32, true), (-1_048_576.0, false)] {
        t.poke("output.weight", 5, &((weight.to_bits() >> 16) as u16).to_le_bytes());
        match convert(&o).map(|_| ()) {
            Ok(()) => assert!(fits, "{weight}"),
            Err(e) => {
                assert!(!fits, "{weight}: {e}");
                let FormatError::Inventory(m) = &e else { panic!("{e}") };
                assert!(m.starts_with("head.q2.params: a value is too large for ") && m.contains("the first inf at byte 0"), "{e}");
            }
        }
        let left = t.artifacts();
        assert_eq!(left.len(), usize::from(fits), "{left:?}");
        left.iter().for_each(|n| std::fs::remove_file(t.dir.path().join(n)).unwrap());
    }
    // Without its screen, the head is converted as it is.
    o.q2_screen = false;
    convert(&o).unwrap();
}

/// A directory that still has a shard of another checkpoint. Both have the norm, and that of the file whose name
/// sorts last went into the artifact; it verified too, against the same directory.
#[test]
fn shards_of_two_checkpoints_are_refused() {
    let t = Tiny::new();
    t.convert().unwrap();
    let old = std::fs::read(t.output()).unwrap();
    let ck = &t.paths.checkpoint;
    let d = Checkpoint::open(ck).unwrap().entry("norm.weight").unwrap().shape[0];
    let twos = 0x4000u16.to_le_bytes().repeat(d as usize);
    std::fs::write(ck.join("consolidated-00002-of-00002.safetensors"), encode(&[("norm.weight".into(), "BF16", vec![d], twos)])).unwrap();

    let mut o = t.options();
    o.force = true;
    let sources = VerifySources { checkpoint: Some(ck.clone()), w25: None };
    for (what, r) in [("dry run", dry_run(&o).map(|_| ())), ("verify", verify(&t.output(), Some(&sources)).map(|_| ())), ("convert", convert(&o).map(|_| ()))] {
        let Err(FormatError::Inventory(m)) = r else { panic!("{what}: {r:?}") };
        let (second, first) =
            (m.find("consolidated-00002-of-00002.safetensors: norm.weight is in "), m.find("consolidated-00001-of-00001.safetensors as well"));
        assert!(second.is_some() && second < first, "{what}: {m}");
    }
    assert!(std::fs::read(t.output()).unwrap() == old);
    assert_eq!(t.artifacts(), ["out.splug"]);
}

/// A header that gives an expert the codes of another. The artifact had that expert twice, and verified: the
/// check reads the checkpoint by the same header.
#[test]
fn a_tensor_with_the_bytes_of_another_is_refused() {
    let t = Tiny::new();
    let shard = t.paths.checkpoint.join("consolidated-00001-of-00001.safetensors");
    let whole = std::fs::read(&shard).unwrap();
    let data = 8 + u64::from_le_bytes(whole[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&whole[8..data]).unwrap();
    header["layers.2.experts.1.w1.weight"]["data_offsets"] = header["layers.2.experts.0.w1.weight"]["data_offsets"].clone();
    let header = header.to_string();
    std::fs::write(&shard, [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &whole[data..]].concat()).unwrap();

    let e = t.convert().map(|_| ()).unwrap_err();
    let (named, inside) = ("layers.2.experts.1.w1.weight begins at byte ", " of the data, inside layers.2.experts.0.w1.weight");
    assert!(matches!(&e, FormatError::Inventory(m) if m.contains(named) && m.ends_with(inside)), "{e}");
    assert_eq!(t.artifacts(), Vec::<String>::new());
    std::fs::write(&shard, whole).unwrap();
    t.convert().expect("the header was put back");
}

/// `META_PROVENANCE` stands between the tokenizer and the payload, and had what the metadata before it happened to
/// leave of the last 2 MiB. If that was too little, the conversion said so when all the rest was written.
#[test]
fn the_record_of_the_sources_has_room_wherever_the_index_ends() {
    let t = Tiny::new();
    let short = t.options();
    // As long as the record of a model with a thousand tensors.
    let long = ConvertOptions { git_sha: "0123456789abcdef".repeat(8 << 10), ..t.options() };
    let before = dry_run(&short).unwrap();
    assert_eq!(dry_run(&long).unwrap().payload_offset, before.payload_offset, "there is room as it is");

    // JSON may end in spaces. These leave 80 KiB, which is room for the short record and none for the long one.
    let params = t.paths.checkpoint.join("params.json");
    let mut text = std::fs::read(&params).unwrap();
    text.resize(text.len() + (before.payload_offset - before.index_bytes - (80 << 10)) as usize, b' ');
    std::fs::write(&params, text).unwrap();
    let (tight, roomy) = (dry_run(&short).unwrap(), dry_run(&long).unwrap());
    assert_eq!((tight.payload_offset, tight.provenance_capacity), (before.payload_offset, 80 << 10));
    assert_eq!((roomy.payload_offset, roomy.provenance_capacity), (before.payload_offset + (2 << 20), 512 << 10));
    assert_eq!(roomy.file_bytes, tight.file_bytes + (2 << 20));
    let report = convert(&long).unwrap();
    assert_eq!(report.file_bytes, roomy.file_bytes);
    let art = Artifact::open(&t.output()).unwrap().0;
    assert_eq!(art.header.payload_offset, roomy.payload_offset);

    // More than there can be room for, known before anything is written.
    let endless = ConvertOptions { git_sha: "0".repeat(520 << 10), force: true, ..t.options() };
    let old = std::fs::read(t.output()).unwrap();
    for r in [dry_run(&endless).map(|_| ()), convert(&endless).map(|_| ())] {
        assert!(matches!(&r, Err(FormatError::Unsupported(m)) if m.contains("META_PROVENANCE has 524288")), "{r:?}");
    }
    assert!(std::fs::read(t.output()).unwrap() == old);
}

/// Where a model stops is in `generation_config.json`, and a checkpoint without one is converted by what its
/// `config.json` says. A file that is there and cannot be read was taken for one that is not.
#[test]
fn a_generation_config_that_cannot_be_read_is_not_an_absent_one() {
    let dir = tempfile::tempdir().unwrap();
    let make = |name: &str, write: &dyn Fn(&Path) -> Result<PathBuf, FormatError>| {
        let d = dir.path().join(name);
        std::fs::create_dir(&d).unwrap();
        write(&d).unwrap()
    };
    let muse = make("muse", &|d| muse::write_checkpoint(d, 7, muse::Variant::default()));
    let qwen4 = make("qwen4", &|d| qwen4::write_checkpoint(d, 7, Form::Fp8));
    for (family, ck, recipe) in [("muse", muse, RecipeId::INT4), ("qwen4", qwen4, RecipeId::FP8)] {
        let o = ConvertOptions { recipe, ..ConvertOptions::new(&ck, dir.path().join("a.splug")) };
        let file = ck.join("generation_config.json");
        let _ = std::fs::remove_file(&file);
        dry_run(&o).unwrap_or_else(|e| panic!("{family} without the file: {e}"));
        let refused = |what: &str| match dry_run(&o) {
            Err(FormatError::Io(m)) => assert!(m.contains("generation_config.json"), "{family}, {what}: {m}"),
            other => panic!("{family}, {what}: {:?}", other.map(|p| p.tensors.len())),
        };
        // What a download that was cut short leaves: a link into a store that does not have the file.
        std::os::unix::fs::symlink(ck.join("blobs/0123"), &file).unwrap();
        refused("a link to a file that is gone");
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        refused("a directory");
        std::fs::remove_dir(&file).unwrap();
    }
}

/// A tokenizer without a single token, for a model without a vocabulary to say so.
#[test]
fn a_tokenizer_without_tokens_is_refused_by_name() {
    let t = Tiny::new();
    let file = t.paths.checkpoint.join("tekken.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    v["vocab"] = serde_json::json!([]);
    v["special_tokens"] = serde_json::json!([]);
    v["config"]["default_vocab_size"] = 0.into();
    v["config"]["default_num_special_tokens"] = 0.into();
    std::fs::write(&file, v.to_string()).unwrap();
    let r = dry_run(&t.options()).map(|p| p.tensors.len());
    assert!(matches!(&r, Err(FormatError::Inventory(m)) if m.contains("tekken.json") && m.contains("no tokens")), "{r:?}");
}

/// A tekken.json whose pattern does not compile, or in which a byte is no token: every text has to be a list of
/// tokens. No runtime loads such an artifact, and it converted and verified. (A tokenizer.json with either was
/// refused already.)
#[test]
fn a_tekken_file_that_no_runtime_loads_is_refused_before_a_conversion() {
    let t = Tiny::new();
    let file = t.paths.checkpoint.join("tekken.json");
    let good: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    let refused = |v: &serde_json::Value, says: &str| {
        std::fs::write(&file, v.to_string()).unwrap();
        let r = dry_run(&t.options()).map(|p| p.tensors.len());
        assert!(matches!(&r, Err(FormatError::Inventory(m)) if m.contains("tekken.json: ") && m.contains(says)), "{says}: {r:?}");
        assert!(t.convert().is_err(), "{says}");
        assert_eq!(t.artifacts(), Vec::<String>::new(), "{says}");
    };
    let mut v = good.clone();
    v["config"]["pattern"] = "(".into();
    refused(&v, "tokenizer pattern: ");
    // The token `A` gives its place to three bytes that are no other token's.
    let mut v = good.clone();
    assert_eq!(v["vocab"][0x41]["token_bytes"], "QQ==");
    v["vocab"][0x41]["token_bytes"] = "9fb3".into();
    v["vocab"][0x41]["token_str"] = serde_json::Value::Null;
    refused(&v, "no token for byte 0x41");
    // As it was.
    std::fs::write(&file, good.to_string()).unwrap();
    t.convert().unwrap();
}

/// A shortlist is the draft head's. For a checkpoint whose parameters say that it has no draft layer, the
/// conversion took the file, wrote an artifact without a draft head, and named the shortlist among its sources.
#[test]
fn a_shortlist_for_a_checkpoint_without_a_draft_layer_is_refused() {
    let t = Tiny::new();
    let file = t.paths.checkpoint.join("params.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    v["mtp"]["n_layers"] = 0.into();
    std::fs::write(&file, v.to_string()).unwrap();
    let says = |r: Result<usize, FormatError>| {
        assert!(matches!(&r, Err(FormatError::Inventory(m)) if m.contains("a shortlist is the draft head's") && m.contains("mtp.n_layers")), "{r:?}");
    };
    says(dry_run(&t.options()).map(|p| p.tensors.len()));
    says(t.convert().map(|r| r.tensors));
    assert_eq!(t.artifacts(), Vec::<String>::new());
    let mut rows = t.options();
    (rows.shortlist, rows.shortlist_rows) = (None, Some(256));
    says(dry_run(&rows).map(|p| p.tensors.len()));
    (rows.shortlist_rows, rows.shortlist_first) = (None, Some(256));
    says(dry_run(&rows).map(|p| p.tensors.len()));
    says(convert(&rows).map(|r| r.tensors));
    // Without one, it is the model without its drafter.
    let mut o = t.options();
    o.shortlist = None;
    let plan = dry_run(&o).unwrap();
    assert!(plan.tensors.iter().all(|t| !t.name.starts_with("mtp.")));
    convert(&o).unwrap();
}

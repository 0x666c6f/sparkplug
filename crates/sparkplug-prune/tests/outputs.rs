//! A pack takes the place of an earlier pack and of no other file, and no command writes over a file
//! that it reads.
//!
//! The pack of `model.splug` is called `model.sppr`. The two names are one completion of the shell
//! apart, and a finished pack is renamed over whatever has its name. So these tests look at the
//! whole directory before and after, byte for byte: a refusal changes nothing in it, leaves nothing
//! behind, and comes before the first expert is read.
use std::collections::BTreeMap;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

use sparkplug_core::RecipeId;
use sparkplug_format::fixture as ffx;
use sparkplug_format::Artifact;

use sparkplug_prune::fixture::LayerFixture;
use sparkplug_prune::mmap::MappedPack;
use sparkplug_prune::payload::PayloadKind;
use sparkplug_prune::pipeline::{repack, MaskSource, RepackOptions};
use sparkplug_prune::source::{small_geom, ExpertSource, FixtureSource, Parts, SourceLayer};
use sparkplug_prune::splug::SplugSource;
use sparkplug_prune::{PruneError, Result};

const EXACT: MaskSource = MaskSource::Scan { epsilon: None };
const SHARD: &str = "consolidated-00001-of-00001.safetensors";

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Out {
    let out = Command::new(env!("CARGO_BIN_EXE_sparkplug-prune")).args(args).output().expect("the binary runs");
    Out { code: out.status.code().expect("an exit code"), stdout: String::from_utf8(out.stdout).unwrap(), stderr: String::from_utf8(out.stderr).unwrap() }
}

fn ok(args: &[&str]) {
    let out = run(args);
    assert_eq!(out.code, 0, "`{}` failed:\n{}\n{}", args.join(" "), out.stdout, out.stderr);
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Everything below a directory: a file with its bytes, a symlink with the path in it.
fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let kind = std::fs::symlink_metadata(&path).unwrap().file_type();
        let bytes = if kind.is_dir() {
            all.extend(contents(&path));
            Vec::new()
        } else if kind.is_symlink() {
            std::fs::read_link(&path).unwrap().into_os_string().into_encoded_bytes()
        } else {
            std::fs::read(&path).unwrap()
        };
        all.insert(path, bytes);
    }
    all
}

/// The paths that came, went or have other bytes.
fn changed(before: &BTreeMap<PathBuf, Vec<u8>>, after: &BTreeMap<PathBuf, Vec<u8>>) -> Vec<PathBuf> {
    let gone = before.keys().filter(|p| !after.contains_key(*p));
    gone.chain(after.iter().filter(|(p, bytes)| before.get(*p) != Some(bytes)).map(|(p, _)| p)).cloned().collect()
}

/// Runs a command that has to refuse its output, and holds the directory against what it was.
fn refused(dir: &Path, args: &[&str], why: &str) {
    let before = contents(dir);
    let out = run(args);
    let touched = changed(&before, &contents(dir));
    assert!(touched.is_empty(), "`{}` changed {touched:?}:\n{}{}", args.join(" "), out.stdout, out.stderr);
    assert!(out.code == 1 && out.stdout.is_empty(), "`{}` exits with {} and says:\n{}", args.join(" "), out.code, out.stdout);
    assert!(out.stderr.contains(why), "`{}`: no `{why}` in: {}", args.join(" "), out.stderr);
}

#[test]
fn no_command_writes_over_what_it_reads() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let (ckpt, trace, masks) = (at("ckpt"), at("routes.jsonl"), at("masks.sppr"));
    ok(&["fixture", s(&ckpt), "--layers", "2", "--experts", "6", "--dead", "0.3", "--routes", s(&trace)]);
    let (shard, params) = (ckpt.join(SHARD), ckpt.join("params.json"));
    std::fs::write(&params, r#"{"hybrid_layer_pattern": "MM"}"#).unwrap();
    ok(&["repack", s(&ckpt), "-o", s(&masks), "--masks-only", "--census"]);

    // The same files by other names: a detour, a symlink, a hard link.
    let (detour, link, twin, masks_twin) = (ckpt.join("../ckpt").join(SHARD), at("link.safetensors"), at("twin.jsonl"), at("twin.sppr"));
    symlink(&shard, &link).unwrap();
    std::fs::hard_link(&trace, &twin).unwrap();
    std::fs::hard_link(&masks, &masks_twin).unwrap();

    let input = |args: &[&str]| refused(dir.path(), args, "is an input of this command");
    // A pack over the checkpoint that it is made from, named as a directory or as a shard.
    for source in [&ckpt, &shard] {
        for out in [&shard, &detour, &link] {
            input(&["repack", s(source), "-o", s(out)]);
        }
    }
    input(&["repack", s(&ckpt), "-o", s(&params)]);
    // The masks of a census, which took a read of the whole model, over themselves.
    for out in [&masks, &masks_twin] {
        input(&["repack", s(&ckpt), "--masks-from", s(&masks), "-o", s(out)]);
    }
    // A report over the checkpoint, the trace or the pack that it reports on.
    for out in [&shard, &detour, &link, &params] {
        input(&["analyze", s(&ckpt), "--json", s(out)]);
    }
    for out in [&trace, &twin] {
        input(&["calibrate", s(&trace), "--json", s(out)]);
    }
    input(&["calibrate", s(&trace), "--pack", s(&masks), "--json", s(&masks)]);

    // The same commands with names of their own, twice: an earlier output makes way.
    let (pack, report) = (at("experts.sppr"), at("report.json"));
    for _ in 0..2 {
        ok(&["repack", s(&ckpt), "--masks-from", s(&masks), "-o", s(&pack)]);
        ok(&["analyze", s(&ckpt), "--json", s(&report)]);
        ok(&["calibrate", s(&trace), "--pack", s(&masks), "--json", s(&report)]);
    }
    // And a file of the checkpoint's directory that is not read is nobody's input.
    ok(&["analyze", s(&ckpt), "--json", s(&ckpt.join("census.json"))]);
}

#[test]
fn a_pack_takes_the_place_of_no_file_that_is_not_a_pack() {
    // Files that the command does not read, and that are no less lost if a pack is renamed over
    // them: another model, a shard of another checkpoint, a text. And a directory, which the rename
    // alone would find out about at the very end.
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let ckpt = at("ckpt");
    ok(&["fixture", s(&ckpt), "--layers", "1", "--experts", "4"]);
    ok(&["fixture", s(&at("other")), "--layers", "1", "--experts", "4", "--seed", "2"]);
    let (_, report) = ffx::build_artifact(dir.path(), 30, RecipeId::MXFP4).unwrap();
    std::fs::write(at("notes.txt"), "what the last run said\n").unwrap();
    symlink(&report.output, at("latest.sppr")).unwrap();

    for out in [&report.output, &at("other").join(SHARD), &at("notes.txt"), &at("latest.sppr")] {
        refused(dir.path(), &["repack", s(&ckpt), "-o", s(out)], "is not a prune pack");
    }
    refused(dir.path(), &["repack", s(&ckpt), "-o", s(&at("other"))], "is not a regular file");

    // An empty file, as `mktemp` leaves it, has nothing to lose.
    std::fs::write(at("empty"), "").unwrap();
    ok(&["repack", s(&ckpt), "-o", s(&at("empty"))]);
    ok(&["verify", s(&at("empty")), "--source", s(&ckpt), "--per-layer", "0"]);
}

#[test]
fn a_fixture_takes_the_place_of_no_checkpoint() {
    // Its shard has the name that the only shard of a real checkpoint has.
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    let args = ["fixture", s(&ckpt), "--layers", "1", "--experts", "4"];
    ok(&args);
    refused(dir.path(), &args, "is there already");
    refused(dir.path(), &[&args[..], &["--seed", "2", "--routes", s(&dir.path().join("routes.jsonl"))]].concat(), "is there already");
    // Nor does its own trace take the place of the shard.
    let shard = dir.path().join("own").join(SHARD);
    let out = run(&["fixture", s(shard.parent().unwrap()), "--layers", "1", "--experts", "4", "--routes", s(&shard)]);
    assert!(out.code == 1 && out.stderr.contains("give the trace another name"), "{} {}", out.code, out.stderr);
    ok(&["prove", s(&shard)]);
    // Next to what else is in a directory there is room for one.
    std::fs::create_dir(dir.path().join("notes")).unwrap();
    std::fs::write(dir.path().join("notes/todo.txt"), "sleep\n").unwrap();
    ok(&["fixture", s(&dir.path().join("notes")), "--layers", "1", "--experts", "4"]);
    assert_eq!(std::fs::read(dir.path().join("notes/todo.txt")).unwrap(), b"sleep\n");
}

#[test]
fn an_artifact_outlives_a_pack_that_is_given_its_name() {
    for recipe in [RecipeId::MXFP4, RecipeId::W25_INT4_MXFP8] {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = ffx::build_artifact(dir.path(), 31, recipe).unwrap();
        let model = &report.output;
        refused(dir.path(), &["repack", s(model), "-o", s(model)], "is an input of this command");
        refused(dir.path(), &["analyze", s(model), "--json", s(model)], "is an input of this command");

        // The library holds to it without the command line in front of it.
        let before = contents(dir.path());
        let source = SplugSource::open(model).unwrap();
        let refusal = repack(&source, EXACT, model, &RepackOptions::default()).unwrap_err();
        assert!(matches!(&refusal, PruneError::Invalid(m) if m.contains("is not a prune pack")), "{refusal}");
        assert_eq!(changed(&before, &contents(dir.path())), Vec::<PathBuf>::new());
        assert_eq!(Artifact::open(model).unwrap().0.header.uuid, source.source_id());

        // Next to it there is room for one.
        let pack = model.with_extension("sppr");
        ok(&["repack", s(model), "-o", s(&pack)]);
        assert_eq!(changed(&before, &contents(dir.path())), [pack]);
    }
}

/// A source whose experts must not be read.
struct Unread(FixtureSource);

impl ExpertSource for Unread {
    fn describe(&self) -> String {
        self.0.describe()
    }

    fn layers(&self) -> &[SourceLayer] {
        self.0.layers()
    }

    fn read(&self, _: usize, _: u32, _: Parts, _: &mut Vec<u8>) -> Result<()> {
        panic!("an expert is read for a pack that has no place to go to");
    }

    fn source_id(&self) -> [u8; 16] {
        self.0.source_id()
    }
}

#[test]
fn an_output_is_refused_before_the_first_expert_is_read() {
    let layers = |seed| {
        let kind = PayloadKind::Mxfp4;
        FixtureSource::new(vec![("layers.0".to_string(), LayerFixture::generate(0, kind, small_geom(kind, false), 4, seed, 0.3))])
    };
    let dir = tempfile::tempdir().unwrap();
    let dst = dir.path().join("experts.sppr");
    std::fs::write(&dst, "not a pack").unwrap();
    let unread = Unread(layers(1));
    for there in [&dst, dir.path()] {
        assert!(matches!(repack(&unread, EXACT, there, &RepackOptions::default()), Err(PruneError::Invalid(_))), "{}", there.display());
    }
    assert_eq!(std::fs::read(&dst).unwrap(), b"not a pack");

    // A pack that a later one replaces is replaced whole: what is there then is the later one.
    std::fs::remove_file(&dst).unwrap();
    for seed in [1, 2] {
        let source = layers(seed);
        let report = repack(&source, EXACT, &dst, &RepackOptions::default()).unwrap();
        let mapped = MappedPack::open(&dst).unwrap();
        let view = mapped.view().unwrap();
        view.verify().unwrap();
        assert_eq!((view.header(), view.header().source_id), (&report.header, source.source_id()));
    }
    assert_eq!(contents(dir.path()).len(), 1, "the pack alone");
}

//! What `verify` makes of the files that it is told to compare an artifact with (WEIGHT_FORMAT.md §8.2 step 5): those
//! of another model are an error that says so, whatever they hold. CPU only, tiny fixtures.
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::weights::{TensorDesc, TensorFormat, TensorRole};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::convert::stage;
use sparkplug_format::fixture::{self, dense, muse, muse_packed, qwen4, Unsealed};
use sparkplug_format::formats::w25::{encode_file, W25File, W25Header};
use sparkplug_format::{dry_run, verify, Artifact, ConvertOptions, FormatError, VerifySources};

fn against(checkpoint: Option<&Path>, w25: Option<&Path>) -> VerifySources {
    VerifySources { checkpoint: checkpoint.map(PathBuf::from), w25: w25.map(PathBuf::from) }
}

/// The message of a refusal of the sources.
fn mismatch<T: std::fmt::Debug>(what: &str, r: Result<T, FormatError>) -> String {
    match r {
        Err(FormatError::Inventory(m)) => m,
        other => panic!("{what}: {other:?}"),
    }
}

/// The file's records were read by its own directory, at places that its own geometry gives: one with fewer layers
/// than the artifact ended in a panic, and one with other layers in a message about damaged weights.
#[test]
fn a_w25_file_of_another_model_is_refused_before_a_record_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, built) = fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
    let good = verify(&built.output, Some(&against(None, Some(&paths.w25)))).unwrap();
    let alone = verify(&built.output, None).unwrap();
    assert_eq!(good.sampled_rows, alone.sampled_rows + 3, "the first, the middle and the last expert");

    let file = W25File::open(&paths.w25).unwrap();
    let h = file.header.clone();
    let mut records = vec![0u8; (h.num_experts as u64 * h.record_bytes()) as usize];
    file.read_records(0, 0, &mut records).unwrap();
    let sublayer = file.entries[0].ckpt_layer_idx;
    let fit = |h: &W25Header| vec![0u8; (h.num_experts as u64 * h.record_bytes()) as usize];
    let none = W25Header { num_layers: 0, ..h.clone() };
    let two = W25Header { num_layers: 2, ..h.clone() };
    let (narrow, few) = (W25Header { k_lat: h.k_lat / 2, ..h.clone() }, W25Header { num_experts: h.num_experts / 2, ..h.clone() });
    for (what, bytes, says) in [
        ("no layers", encode_file(&none, &[]), "directory lists sublayers []"),
        ("another layer", encode_file(&h, &[(sublayer + 1, records.clone())]), "directory lists sublayers"),
        ("a layer more", encode_file(&two, &[(sublayer, records.clone()), (sublayer + 1, records.clone())]), "directory lists sublayers"),
        ("narrower experts", encode_file(&narrow, &[(sublayer, fit(&narrow))]), "geometry E=8 n_mid=128 k_lat=32"),
        ("fewer experts", encode_file(&few, &[(sublayer, fit(&few))]), "geometry E=4"),
        ("a part of the file", encode_file(&h, &[(sublayer, records.clone())])[..5000].to_vec(), "file is 5000 bytes"),
    ] {
        let other = dir.path().join("other.w25");
        std::fs::write(&other, bytes).unwrap();
        let m = mismatch(what, verify(&built.output, Some(&against(None, Some(&other)))));
        assert!(m.contains("other.w25") && m.contains(says), "{what}: {m}");
    }
}

/// An artifact with the checkpoint's own experts has nothing in common with a W25 file: that it "verifies against"
/// one would be true of any. A conversion that is given the file and does not take it still verifies.
#[test]
fn a_w25_file_is_refused_for_an_artifact_without_its_experts() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, built) = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap();
    let m = mismatch("mxfp4", verify(&built.output, Some(&against(None, Some(&paths.w25)))));
    assert!(m.contains("no W25 experts"), "{m}");
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("again.splug"));
    (o.recipe, o.w25) = (RecipeId::MXFP4, Some(paths.w25.clone()));
    let mut staged = stage(&o).unwrap();
    staged.verify().unwrap();
    staged.publish().unwrap();
}

/// The parameters of a hybrid are stored as they are in the checkpoint, so that nothing can have been misread. But the
/// checkpoint at hand may be another one, of the same shapes: one that is still being trained, say.
#[test]
fn a_hybrid_artifact_is_held_to_the_parameters_of_the_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (paths, built) = fixture::build_artifact(dir.path(), 7, RecipeId::MXFP4).unwrap();
    let sources = against(Some(&paths.checkpoint), None);
    verify(&built.output, Some(&sources)).unwrap();
    let file = paths.checkpoint.join("params.json");
    let good: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for (at, value, says) in [
        ("/norm_eps", json!(1e-3), "norm_eps 0.00001 (the checkpoint: 0.001)"),
        ("/squared_relu_tanh_clamp_scale", json!(8.0), "squared_relu_tanh_clamp_scale 16.0 (the checkpoint: 8.0)"),
        ("/moe/num_experts_per_tok", json!(1), "moe {"),
    ] {
        let mut other = good.clone();
        assert!(other.pointer(at).is_some_and(|v| *v != value), "{at}: {other}");
        *other.pointer_mut(at).unwrap() = value;
        std::fs::write(&file, other.to_string()).unwrap();
        match verify(&built.output, Some(&sources)) {
            Err(FormatError::Invalid(m)) => assert!(m.contains("META_PARAMS is not what this checkpoint converts to") && m.contains(says), "{at}: {m}"),
            other => panic!("{at}: {other:?}"),
        }
    }
    // The same values, written in another way.
    std::fs::write(&file, good.to_string()).unwrap();
    verify(&built.output, Some(&sources)).unwrap();
}

/// Gives a tensor of a checkpoint another type or shape: its header is written anew, its bytes stay.
fn describe(ck: &Path, name: &str, dtype: &str, shape: &[u64]) {
    let open = Checkpoint::open(ck).unwrap();
    let path = &open.shards[open.entry(name).unwrap().shard].path;
    let mut b = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&b[8..8 + n]).unwrap();
    (header[name]["dtype"], header[name]["shape"]) = (json!(dtype), json!(shape));
    let mut text = header.to_string().into_bytes();
    assert!(text.len() <= n + 8, "{name}: {} bytes instead of {n}", text.len());
    text.resize(n.max(text.len()).next_multiple_of(8), b' ');
    b.splice(..8 + n, [&(text.len() as u64).to_le_bytes()[..], &text].concat());
    std::fs::write(path, b).unwrap();
    Checkpoint::open(ck).unwrap();
}

/// A checkpoint with the right parameters and other tensors. `verify` read as many of their values as a row of its own
/// tensor has: rows of another width ended in a panic of the quantizer, and other types in whatever their bits say. The
/// converter counted the elements of what it copies and took embeddings that lay the other way round.
#[test]
fn a_checkpoint_of_other_shapes_or_types_is_refused_before_a_row_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let sub = |name: &str| {
        let d = dir.path().join(name);
        std::fs::create_dir(&d).unwrap();
        d
    };
    let hybrid = fixture::build_artifact(&sub("hybrid"), 7, RecipeId::W25_INT4_MXFP8).unwrap();
    let stock = fixture::build_artifact(&sub("stock"), 7, RecipeId::MXFP4).unwrap();
    let native = dense::build_artifact(&sub("native"), 7, dense::Variant::NATIVE).unwrap();
    let hf = dense::build_artifact(&sub("hf"), 7, dense::Variant::HF).unwrap();
    let muse = muse::build_artifact(&sub("muse"), 7, muse::Variant::default()).unwrap();
    let packed = muse_packed::build_artifact(&sub("packed"), 7, muse_packed::Favourites::None, false).unwrap();
    let qwen4 = qwen4::build_artifact(&sub("qwen4"), 7, RecipeId::INT4_FP8).unwrap();
    let families: [(&str, PathBuf, PathBuf, &[&str]); 7] = [
        (
            "hybrid",
            hybrid.0.checkpoint,
            hybrid.1.output,
            &["output.weight", "tok_embeddings.weight", "layers.0.attention.wq.weight", "layers.2.attention.wk.weight"],
        ),
        ("stock", stock.0.checkpoint, stock.1.output, &["layers.2.experts.5.w1.weight", "layers.2.experts.0.w2.weight_scale"]),
        ("native", native.0, native.1.output, &["output.weight", "layers.1.attention.wq.weight", "layers.2.feed_forward.w2.weight"]),
        ("hf", hf.0, hf.1.output, &["lm_head.weight", "model.layers.1.self_attn.v_proj.weight", "model.norm.weight"]),
        ("muse", muse.0, muse.1.output, &["model.language_model.embed_tokens.weight", "model.language_model.layers.1.mlp.up_proj.weight"]),
        (
            "packed",
            packed.0,
            packed.1.output,
            &["model.language_model.layers.1.mlp.up_proj.weight_packed", "model.language_model.layers.0.self_attn.q_proj.weight_scale"],
        ),
        ("qwen4", qwen4.0, qwen4.1.output, &["lm_head.weight", "model.language_model.layers.1.mlp.gate.weight"]),
    ];
    for (family, ck, artifact, tensors) in families {
        let sources = against(Some(&ck), None);
        verify(&artifact, Some(&sources)).unwrap_or_else(|e| panic!("{family}: {e}"));
        let mut again = ConvertOptions::new(&ck, dir.path().join("again.splug"));
        again.recipe = Artifact::open(&artifact).unwrap().0.recipe();
        dry_run(&again).unwrap_or_else(|e| panic!("{family}: {e}"));
        for name in tensors {
            let e = Checkpoint::open(&ck).unwrap().entry(name).unwrap_or_else(|e| panic!("{family}: {e}")).clone();
            // As many elements, and as many bytes to each of them.
            let shape = match e.shape[..] {
                [n] => vec![n / 2, 2],
                [n, 1] => vec![1, n],
                [n, k] => vec![n * 2, k / 2],
                _ => panic!("{name}: {:?}", e.shape),
            };
            let dtype = match e.dtype.as_str() {
                "BF16" => "F16",
                "F16" => "BF16",
                "U8" => "I8",
                other => panic!("{name}: {other}"),
            };
            for (dtype, shape) in [(e.dtype.as_str(), &shape), (dtype, &e.shape)] {
                describe(&ck, name, dtype, shape);
                for m in [mismatch(name, verify(&artifact, Some(&sources))), mismatch(name, dry_run(&again))] {
                    assert!(m.contains(name) && m.contains("checkpoint has"), "{family}: {m}");
                }
            }
            describe(&ck, name, &e.dtype, &e.shape);
        }
        verify(&artifact, Some(&sources)).unwrap_or_else(|e| panic!("{family}, as it was: {e}"));
    }
}

/// A tensor of a later version is ignored (§3.1), whatever its name: here that of the Q2 screen, which this artifact was
/// made without. By that name it was held to the screen of the head.
#[test]
fn a_tensor_of_an_unknown_role_is_not_taken_for_one_that_was_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
    let mut o = ConvertOptions::new(&paths.checkpoint, dir.path().join("without.splug"));
    (o.recipe, o.q2_screen) = (RecipeId::MXFP4, false);
    sparkplug_format::convert(&o).unwrap();
    let good = Unsealed::read(&o.output).unwrap();
    for name in ["head.q2.codes", "head.q2.params"] {
        let mut u = good.clone();
        let i = u.tensors.iter().position(|t| t.role == TensorRole::HeadInt4 as u16).unwrap();
        let later = TensorDesc { name: name.into(), role: 0x0099, format: TensorFormat::RawBf16 as u16, bytes: 0, ..u.tensors[i].clone() };
        u.tensors.insert(i, later);
        let p = dir.path().join("later.splug");
        std::fs::write(&p, u.seal()).unwrap();
        let r = verify(&p, Some(&against(Some(&paths.checkpoint), None))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(r.unknown, [name]);
    }
}

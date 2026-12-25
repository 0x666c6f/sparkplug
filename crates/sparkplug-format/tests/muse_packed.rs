//! Muse-Glimmer's INT4 release and its drafter's at seam S3 (docs/MUSE_W7.md §2): an artifact holds the
//! codes of the release, the weights they stand for are those of the release's own formula, bit for bit, and
//! a release that is not whole or says something else of its codes is refused by the name of what is wrong.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sparkplug_core::layouts::packed_int4::{decode, decode_row, row_factor, row_stride};
use sparkplug_core::numerics::{f32_bytes, round_bf16};
use sparkplug_core::weights::{MetaKind, TensorFormat, TensorRole as R, WeightStore};
use sparkplug_core::{ArchId, RecipeId};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::convert::safetensors::{self, Checkpoint};
use sparkplug_format::convert::{default_recipe, dflash, keys::Keys, muse, SecKey};
use sparkplug_format::fixture::muse_packed::{self as fx, drafter as own, Favourites, Form};
use sparkplug_format::fixture::{dense as llama, muse as bf16, parts::Parts, VOCAB};
use sparkplug_format::formats::packed_int4::rms_factor;
use sparkplug_format::{convert, dry_run, verify, verify_with_drafter, ConvertOptions, MemStore, Plan, VerifySources};

const SEED: u64 = 7;

fn options(ck: &Path, drafter: Option<&Path>, recipe: RecipeId) -> ConvertOptions {
    let mut o = ConvertOptions::new(ck, ck.with_extension("splug"));
    (o.drafter, o.recipe) = (drafter.map(Path::to_path_buf), recipe);
    (o.reproducible, o.force) = (true, true);
    o
}

fn against(ck: &Path) -> VerifySources {
    VerifySources { checkpoint: Some(ck.to_path_buf()), w25: None }
}

/// A tensor of a checkpoint: name, type, shape, bytes.
type Entry = (String, &'static str, Vec<u64>, Vec<u8>);

/// Rewrites the tensors of a checkpoint as `edit` leaves them, in one shard.
fn rewrite(ck: &Path, edit: impl Fn(&mut Vec<Entry>)) {
    let src = Checkpoint::open(ck).unwrap();
    let mut names: Vec<&String> = src.tensors.keys().collect();
    names.sort();
    let entry = |n: &&String| {
        let e = src.entry(n).unwrap();
        let dtype = ["U8", "I8", "F16", "BF16"].into_iter().find(|d| *d == e.dtype).unwrap();
        ((*n).clone(), dtype, e.shape.clone(), src.read(n).unwrap())
    };
    let mut list: Vec<Entry> = names.iter().map(entry).collect();
    edit(&mut list);
    for s in &src.shards {
        std::fs::remove_file(&s.path).unwrap();
    }
    let _ = std::fs::remove_file(ck.join("model.safetensors.index.json"));
    std::fs::write(ck.join("model.safetensors"), safetensors::encode(&list)).unwrap();
}

fn duplicate(from: &Path, to: PathBuf) -> PathBuf {
    std::fs::create_dir_all(&to).unwrap();
    for file in std::fs::read_dir(from).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), to.join(file.file_name())).unwrap();
    }
    to
}

fn find<'a>(list: &'a mut [Entry], name: &str) -> &'a mut Entry {
    list.iter_mut().find(|t| t.0 == name).unwrap_or_else(|| panic!("no {name}"))
}

/// The weights of a tensor of packed codes, as a kernel reads them.
fn weights(s: &MemStore, role: R, layer: Option<usize>) -> Vec<f32> {
    let t = s.tensor(role, layer.map(|l| l as u16)).unwrap();
    let (n, k) = (t.desc.dims()[0] as usize, t.desc.dims()[1] as usize);
    assert_eq!((t.desc.format(), t.desc.group), (Some(TensorFormat::PackedInt4G256), 256), "{role:?}");
    match t.desc.tile_rows {
        1 => t.host.chunks(row_stride(k as u64) as usize).flat_map(|row| decode_row(row, k)).collect(),
        _ => decode(t.host, n, k),
    }
}

/// The tensors `names` of a checkpoint, one after the other.
fn source(ck: &Checkpoint, names: &[String]) -> Vec<f32> {
    names.iter().flat_map(|n| ck.read_f32(n).unwrap()).collect()
}

#[test]
fn every_module_keeps_its_codes_and_stands_for_the_weights_of_the_formula() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = fx::build_artifact(dir.path(), SEED, Favourites::Four, false).unwrap();
    assert_eq!(default_recipe(&ck, false).unwrap(), RecipeId::PACKED_INT4);
    // The bytes of every module were compared with the release's: `verify` says it looked at each of them.
    let v = r.verify.as_ref().unwrap();
    assert_eq!((r.tensors, v.sampled_tensors), (7 * fx::LAYERS + 4, 7 * fx::LAYERS + 4), "{v:?}");
    assert_eq!(r.lossless_tensors, r.tensors);
    let s = MemStore::open(&r.output).unwrap();
    assert_eq!((s.arch_id(), s.recipe()), (ArchId::TINY_DENSE, RecipeId::PACKED_INT4));

    // The same model in BF16, which the fixture computes from codes that were never packed.
    let twin = Checkpoint::open(&fx::write_checkpoint(dir.path(), SEED, Favourites::Four, Form::Bf16).unwrap()).unwrap();
    let mut modules = 0;
    for l in 0..fx::LAYERS {
        for (role, parts) in [
            (R::AttnQkv, &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"][..]),
            (R::AttnOproj, &["self_attn.o_proj"]),
            (R::MlpW1, &["mlp.gate_proj"]),
            (R::MlpW3, &["mlp.up_proj"]),
            (R::MlpW2, &["mlp.down_proj"]),
        ] {
            let names: Vec<String> = parts.iter().map(|p| format!("model.language_model.layers.{l}.{p}.weight")).collect();
            assert!(weights(&s, role, Some(l)) == source(&twin, &names), "{names:?}");
            modules += names.len();
        }
    }
    // The norms are the release's bytes, those around zero too.
    let release = Checkpoint::open(&ck).unwrap();
    let mut norms = vec![(R::FinalNorm, None, vec!["norm".to_string()])];
    for l in 0..fx::LAYERS {
        for (role, parts) in [
            (R::ResidMixerNorm, ["input_layernorm", "post_attention_layernorm"]),
            (R::ResidFfnNorm, ["pre_feedforward_layernorm", "post_feedforward_layernorm"]),
        ] {
            norms.push((role, Some(l as u16), parts.iter().map(|p| format!("layers.{l}.{p}")).collect()));
        }
    }
    for (role, layer, names) in norms {
        let bytes: Vec<u8> = names.iter().flat_map(|n| release.read(&format!("model.language_model.{n}.weight")).unwrap()).collect();
        assert!(s.tensor(role, layer).unwrap().host == bytes, "{names:?}");
    }
    assert!(weights(&s, R::HeadInt4, None) == source(&twin, &["lm_head.weight".into()]));
    let embed = source(&twin, &["model.language_model.embed_tokens.weight".into()]);
    assert!(weights(&s, R::EmbedTok, None) == embed);
    assert_eq!(modules + 2, fx::MODULES);
    // The rows of the table are the release's, not divided by anything; their factors do that.
    let table = s.tensor(R::EmbedTok, None).unwrap().host;
    for (row, w) in table.chunks(row_stride(fx::D as u64) as usize).zip(embed.chunks(fx::D)) {
        assert_eq!(row_factor(row, fx::D), rms_factor(w, 1e-5));
    }

    let prov: Value = serde_json::from_slice(s.metadata(MetaKind::Provenance).unwrap()).unwrap();
    let notes = prov["notes"].to_string();
    assert!(notes.contains("nothing was quantized") && notes.contains(&format!("left out: {} tensors", fx::VISION_TENSORS)), "{notes}");
    assert_eq!(prov["quantization"], json!({}));
}

#[test]
fn the_drafter_is_a_part_of_the_artifact_and_changes_nothing_of_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, without) = fx::build_artifact(dir.path(), SEED, Favourites::Four, false).unwrap();
    let (_, with) = fx::build_artifact(dir.path(), SEED, Favourites::Four, true).unwrap();
    let own_tensors = 5 + 9 * own::LAYERS;
    assert_eq!(with.lossless_tensors, with.tensors);
    let v = with.verify.as_ref().unwrap();
    assert_eq!((with.tensors, v.sampled_tensors), (without.tensors + own_tensors, without.tensors + own_tensors), "{v:?}");
    let (a, b) = (MemStore::open(&without.output).unwrap(), MemStore::open(&with.output).unwrap());
    for t in a.tensors() {
        let (x, y) = (a.tensor(t.role().unwrap(), t.layer()).unwrap(), b.tensor(t.role().unwrap(), t.layer()).unwrap());
        assert!(x.host == y.host, "{}", t.name);
    }

    let twin = Checkpoint::open(&fx::write_drafter(dir.path(), SEED, Form::Bf16).unwrap()).unwrap();
    let read = |names: &[&str]| source(&twin, &names.iter().map(|n| n.to_string()).collect::<Vec<_>>());
    let raw = |role, layer: Option<usize>| b.tensor(role, layer.map(|l| l as u16)).unwrap();
    assert!(weights(&b, R::DflashTapProj, None) == read(&["fc.weight"]));
    assert_eq!(raw(R::DflashNorms, None).host, [twin.read("hidden_norm.weight").unwrap(), twin.read("norm.weight").unwrap()].concat());
    for (role, name, shape) in [
        (R::DflashSelHidden, "hidden_projection.weight", [own::RANK, fx::D]),
        (R::DflashSelBefore, "predecessor_codebook", [VOCAB, own::RANK]),
        (R::DflashSelAfter, "successor_codebook", [VOCAB, own::RANK]),
    ] {
        let t = raw(role, None);
        assert_eq!((t.host, t.desc.dims()), (&twin.read(&format!("candidate_selector.{name}")).unwrap()[..], &shape.map(|x| x as u32)[..]));
    }
    for j in 0..own::LAYERS {
        let at = Some(fx::LAYERS + j);
        let parts = |names: &[&str]| names.iter().map(|n| format!("layers.{j}.{n}")).collect::<Vec<_>>();
        for (role, names) in [
            (R::DflashQkv, &["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"][..]),
            (R::DflashOproj, &["self_attn.o_proj.weight"]),
            (R::DflashW1, &["mlp.gate_proj.weight"]),
            (R::DflashW3, &["mlp.up_proj.weight"]),
            (R::DflashW2, &["mlp.down_proj.weight"]),
        ] {
            assert!(weights(&b, role, at) == source(&twin, &parts(names)), "{role:?} of layer {j}");
        }
        for (role, names) in [
            (R::DflashLayerNorms, ["input_layernorm.weight", "post_attention_layernorm.weight"]),
            (R::DflashConvBase, ["attention_conv.base_kernel", "mlp_conv.base_kernel"]),
            (R::DflashConvProj, ["attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"]),
        ] {
            assert_eq!(raw(role, at).host, parts(&names).iter().flat_map(|n| twin.read(n).unwrap()).collect::<Vec<u8>>(), "{role:?} of layer {j}");
        }
        let factors = source(&twin, &parts(&["self_attn.q_norm.weight", "self_attn.k_norm.weight"]));
        assert_eq!(raw(R::DflashQkNorm, at).host, f32_bytes(&factors));
    }

    let params = |s: &MemStore| serde_json::from_slice::<Value>(s.metadata(MetaKind::Params).unwrap()).unwrap();
    let mut p = params(&b);
    assert_eq!(
        p["drafter"],
        json!({
            "kind": "dflash2", "n_layers": 2, "n_heads": 8, "n_kv_heads": 4, "head_dim": 32, "hidden_dim": 512, "norm_eps": 1e-5,
            "layer_windows": [12, 12], "target_layers": [0, 1, 3], "mask_token_id": 511, "block_size": 8, "conv_taps": 2, "conv_groups": 16,
            "selector": {"rank": 32, "top_k": 4},
        })
    );
    p.as_object_mut().unwrap().remove("drafter");
    assert_eq!(p, params(&a));
    let prov: Value = serde_json::from_slice(b.metadata(MetaKind::Provenance).unwrap()).unwrap();
    assert_eq!(prov["sources"]["drafter"]["dir_name"], "tiny-dflash2-int4");
    // An artifact with a drafter verifies without the drafter's checkpoint too, and says less of it.
    let some = verify(&with.output, Some(&against(&ck))).unwrap();
    assert_eq!(some.sampled_tensors, without.tensors);
}

/// One wrong bit anywhere in a release's codes: a sample of the rows would mostly miss it.
#[test]
fn verification_compares_every_row_of_the_codes() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, r) = fx::build_artifact(dir.path(), SEED, Favourites::Four, true).unwrap();
    let drafter = dir.path().join("tiny-dflash2-int4");
    let changed = |name: &str, at: usize| {
        let (own, of_the_model) = (dir.path().join("changed"), !name.starts_with("fc.") && !name.starts_with("layers."));
        let _ = std::fs::remove_dir_all(&own);
        let other = match of_the_model {
            true => fx::write_checkpoint(&own, SEED, Favourites::Four, Form::Int4).unwrap(),
            false => fx::write_drafter(&own, SEED, Form::Int4).unwrap(),
        };
        rewrite(&other, |t| find(t, name).3[at] ^= 1);
        let (ck, drafter) = if of_the_model { (&other, &drafter) } else { (&ck, &other) };
        verify_with_drafter(&r.output, Some(&against(ck)), Some(drafter)).map(|_| panic!("{name}: not found")).unwrap_err().to_string()
    };
    for (name, at, tensor, rows) in [
        ("model.language_model.layers.1.mlp.gate_proj.weight_packed", 301 * 128 + 77, "blk.1.mlp.w1", "rows 288 to 304"),
        ("model.language_model.layers.3.self_attn.gate_proj.weight_offset", 2 * 130, "blk.3.attn.qkv", "rows 512 to 528"),
        ("model.language_model.layers.4.mlp.down_proj.weight_scale", 4 * 201 + 2, "blk.4.mlp.w2", "rows 192 to 208"),
        ("model.language_model.embed_tokens.weight_packed", 347 * 128 + 5, "embed.tok", "rows 347 to 348"),
        ("lm_head.weight_offset", 2 * 511, "head.lm", "rows 496 to 512"),
        ("fc.weight_packed", 77 * 384 + 200, "dflash.tap_proj", "rows 64 to 80"),
        ("layers.1.self_attn.v_proj.weight_scale", 2 * 100, "dflash.1.attn.qkv", "rows 480 to 496"),
    ] {
        let m = changed(name, at);
        assert!(m.contains(&format!("{tensor}: ")) && m.contains(rows), "{name}: {m}");
    }
    for (name, tensor) in [
        ("layers.0.mlp_conv.base_kernel", "dflash.0.conv.base"),
        ("layers.1.self_attn.k_norm.weight", "dflash.1.attn.qk_norm"),
        ("model.language_model.layers.2.input_layernorm.weight", "blk.2.attn_norm"),
    ] {
        // In the lower byte: a norm is not rounded either.
        let m = changed(name, 40);
        assert!(m.contains(&format!("{tensor}: ")), "{name}: {m}");
    }
    verify_with_drafter(&r.output, Some(&against(&ck)), Some(&drafter)).unwrap();
}

#[test]
fn a_release_that_is_not_whole_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("whole");
    let (ck, drafter) = (fx::write_checkpoint(&root, SEED, Favourites::None, Form::Int4).unwrap(), fx::write_drafter(&root, SEED, Form::Int4).unwrap());
    let refused = |says: &str, of_the_model: bool, edit: &dyn Fn(&Path)| {
        let copy = dir.path().join("copy");
        let _ = std::fs::remove_dir_all(&copy);
        let [ck, drafter] = [&ck, &drafter].map(|from| duplicate(from, copy.join(from.file_name().unwrap())));
        edit(if of_the_model { &ck } else { &drafter });
        let o = options(&ck, Some(&drafter), RecipeId::PACKED_INT4);
        let m = convert(&o).map(|_| panic!("{says}: converted")).unwrap_err().to_string();
        assert!(m.contains(says), "{says}: {m}");
        assert!(!o.output.exists(), "{says}: left an artifact");
    };
    let up = "model.language_model.layers.3.mlp.up_proj.weight_offset";
    let tensors = |says: &str, of_the_model: bool, edit: &dyn Fn(&mut Vec<Entry>)| refused(says, of_the_model, &|ck| rewrite(ck, edit));
    // Of the model, and of the drafter.
    tensors(&format!("no tensor {up}"), true, &|t| t.retain(|e| e.0 != up));
    tensors("lm_head.weight_scale: expected F16 [512, 1], checkpoint has F16 [256, 2]", true, &|t| find(t, "lm_head.weight_scale").2 = vec![256, 2]);
    tensors(&format!("{up}: expected F16 [512, 1], checkpoint has BF16"), true, &|t| find(t, up).1 = "BF16");
    tensors("does not read: model.language_model.layers.0.mlp.up_proj.weight;", true, &|t| {
        t.push(("model.language_model.layers.0.mlp.up_proj.weight".into(), "BF16", vec![1], vec![0; 2]));
    });
    tensors("no tensor layers.1.mlp.gate_proj.weight_packed", false, &|t| t.retain(|e| e.0 != "layers.1.mlp.gate_proj.weight_packed"));
    tensors("fc.weight_packed: expected U8 [256, 384], checkpoint has U8 [384, 256]", false, &|t| find(t, "fc.weight_packed").2 = vec![384, 256]);
    tensors("does not read: layers.0.self_attn.gate_proj.weight_packed;", false, &|t| {
        t.push(("layers.0.self_attn.gate_proj.weight_packed".into(), "U8", vec![1], vec![0]));
    });
    // A NaN in a scale, an infinity in an offset and in a kernel of the drafter's.
    let k = "model.language_model.layers.2.self_attn.k_proj.weight_scale";
    tensors(&format!("{k}: non-finite values: 1 of 64, the first NaN at [40, 0]"), true, &|t| find(t, k).3[80..82].copy_from_slice(&[0, 0x7E]));
    tensors("fc.weight_offset: non-finite values: 1 of 768", false, &|t| find(t, "fc.weight_offset").3[80..82].copy_from_slice(&[0, 0x7C]));
    tensors("layers.1.mlp_conv.base_kernel[0, 0, 0] is inf", false, &|t| find(t, "layers.1.mlp_conv.base_kernel").3[..2].copy_from_slice(&[0x80, 0x7F]));

    // What it says of its codes.
    let says = |file: &'static str, edit: &'static dyn Fn(&mut Value)| {
        move |ck: &Path| {
            let mut v: Value = serde_json::from_slice(&std::fs::read(ck.join(file)).unwrap()).unwrap();
            edit(&mut v);
            std::fs::write(ck.join(file), v.to_string()).unwrap();
        }
    };
    let layout = "packed_quant_config.json";
    refused(layout, true, &|ck| std::fs::remove_file(ck.join(layout)).unwrap());
    refused("num_modules is 41, and this model has 42", true, &says(layout, &|v| v["language_model"]["num_modules"] = json!(41)));
    refused("`packing_order` is \"high_nibble_even_col\"", true, &says(layout, &|v| v["language_model"]["packing_order"] = json!("high_nibble_even_col")));
    refused("`dequant` is \"(q - 8) * weight_scale\"", false, &says(layout, &|v| v["dequant"] = json!("(q - 8) * weight_scale")));
    refused("quant_method \"nvfp4\"", true, &says("config.json", &|v| v["quantization_config"]["quant_method"] = json!("nvfp4")));
    refused("4 bits in groups of 128", false, &says("config.json", &|v| v["quantization_config"]["group_size"] = json!(128)));
    refused("num_target_layers is 52, and the model's is 5", false, &says("config.json", &|v| v["num_target_layers"] = json!(52)));
}

/// Its own parameters say what an artifact has to hold. `verify` goes by them and needs no checkpoint to
/// name a tensor that is lost, of the model or of its drafter.
#[test]
fn an_artifact_that_lacks_a_tensor_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let (_, r) = fx::build_artifact(dir.path(), SEED, Favourites::None, true).unwrap();
    let whole = Parts::of(&std::fs::read(&r.output).unwrap()).unwrap();
    let check = |p: &Parts| {
        let path = dir.path().join("taken-apart.splug");
        std::fs::write(&path, p.seal().unwrap()).unwrap();
        verify(&path, None).map(|v| v.tensors).map_err(|e| e.to_string())
    };
    assert_eq!(check(&whole), Ok(r.tensors));
    // One of every role: 11 of the model's and 14 of the drafter's.
    let mut roles = BTreeSet::new();
    let one: Vec<&str> = whole.sections.iter().flat_map(|s| &s.tensors).filter(|(t, _)| roles.insert(t.role)).map(|(t, _)| t.name.as_str()).collect();
    assert_eq!((one.len(), one.iter().filter(|n| n.starts_with("dflash.")).count()), (25, 14));
    for name in one {
        let m = check(&whole.clone().without(&[name])).unwrap_err();
        assert!(m.contains("missing") && m.contains(name), "{name}: {m}");
    }
    // The drafter as a whole: an artifact that was converted without one says so in its parameters.
    let names = whole.names();
    let drafter: Vec<&str> = names.iter().map(String::as_str).filter(|n| n.starts_with("dflash.")).collect();
    let m = check(&whole.clone().without(&drafter)).unwrap_err();
    assert!(m.contains("missing") && m.contains(drafter[0]), "{m}");
}

/// The rule is that a model converts from the codes it was released with (docs/MUSE_W7.md §1).
#[test]
fn a_released_model_is_not_quantized_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let refused = |ck: &Path, drafter: Option<&Path>, recipe: RecipeId, says: &str| {
        let m = dry_run(&options(ck, drafter, recipe)).map(|_| panic!("{says}: planned")).unwrap_err().to_string();
        assert!(m.contains(says), "{says}: {m}");
    };
    let int4 = fx::write_checkpoint(&path("a"), SEED, Favourites::None, Form::Int4).unwrap();
    refused(&int4, None, RecipeId::INT4, "recipe int4 on Muse-Glimmer's INT4 release");

    // The BF16 release: under the model's own architecture, not a fixture's.
    let twin = fx::write_checkpoint(&path("b"), SEED, Favourites::None, Form::Bf16).unwrap();
    refused(&twin, None, RecipeId::PACKED_INT4, "convert the INT4 release");
    let config = std::fs::read_to_string(twin.join("config.json")).unwrap();
    std::fs::write(twin.join("config.json"), config.replace("\"sparkplug_arch\": \"tiny_dense\",", "")).unwrap();
    refused(&twin, None, RecipeId::INT4, "convert the INT4 release (meta-models/Muse-Glimmer-1.5-30B-INT4)");
    assert!(default_recipe(&twin, false).unwrap_err().to_string().contains("would make another model"));
    // A fixture may be quantized, but its drafter goes with the release.
    let tiny = bf16::write_checkpoint(&path("c"), SEED, bf16::Variant::default()).unwrap();
    dry_run(&options(&tiny, None, RecipeId::INT4)).unwrap();

    let drafter = fx::write_drafter(&path("d"), SEED, Form::Int4).unwrap();
    let plain = fx::write_drafter(&path("d"), SEED, Form::Bf16).unwrap();
    refused(&int4, Some(&plain), RecipeId::PACKED_INT4, "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant");
    refused(&tiny, Some(&drafter), RecipeId::INT4, "another model's drafter");
    let other = llama::write_checkpoint(&path("e"), SEED, llama::Variant::HF).unwrap();
    refused(&other, Some(&drafter), RecipeId::INT4, "a DFlash-2 drafter is Muse-Glimmer's");
    refused(&other, None, RecipeId::PACKED_INT4, "this checkpoint has none");

    let (ck, r) = fx::build_artifact(&path("f"), SEED, Favourites::None, false).unwrap();
    let m = verify_with_drafter(&r.output, Some(&against(&ck)), Some(&drafter)).unwrap_err().to_string();
    assert!(m.contains("the artifact has no drafter"), "{m}");
}

/// Two conversions give one file, and the tokens that a fixture favours are in the head alone.
#[test]
fn one_release_one_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let build = |name: &str, f| fx::build_artifact(&path(name), SEED, f, true).unwrap().1;
    let (a, b) = (build("a", Favourites::None), build("b", Favourites::None));
    assert_eq!(std::fs::read(&a.output).unwrap(), std::fs::read(&b.output).unwrap());
    let (a, four) = (MemStore::open(&a.output).unwrap(), MemStore::open(&build("four", Favourites::Four).output).unwrap());
    let differ: Vec<&str> = a.tensors().iter().zip(four.tensors()).filter(|(x, y)| slice(&a, x) != slice(&four, y)).map(|(x, _)| x.name.as_str()).collect();
    assert_eq!(differ, ["head.lm"]);
}

fn slice<'a>(s: &'a MemStore, t: &sparkplug_core::weights::TensorDesc) -> &'a [u8] {
    s.tensor(t.role().unwrap(), t.layer()).unwrap().host
}

/// The scales and the offsets are what makes these codes another format than INT4-g32: a fixture without
/// fractional offsets or without FP16 subnormals would not show a reader that rounds the ones or drops the others.
#[test]
fn the_fixture_has_what_the_format_allows() {
    let dir = tempfile::tempdir().unwrap();
    let ck = Checkpoint::open(&fx::write_checkpoint(dir.path(), SEED, Favourites::None, Form::Int4).unwrap()).unwrap();
    let all = |part: &str| -> Vec<f32> {
        let mut names: Vec<&String> = ck.tensors.keys().filter(|n| n.ends_with(part) && !n.contains("vision")).collect();
        names.sort();
        assert_eq!(names.len(), fx::MODULES);
        names
            .iter()
            .flat_map(|n| ck.read(n).unwrap())
            .collect::<Vec<u8>>()
            .chunks(2)
            .map(|b| sparkplug_core::numerics::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    };
    let (scales, offsets) = (all("weight_scale"), all("weight_offset"));
    assert!(scales.iter().all(|s| *s > 0.0));
    let subnormal = scales.iter().filter(|s| **s < 2f32.powi(-14)).count();
    let whole = offsets.iter().filter(|o| o.fract() == 0.0).count();
    let (lo, hi) = offsets.iter().fold((0f32, -15f32), |(lo, hi), o| (lo.min(*o), hi.max(*o)));
    eprintln!("{} runs: {subnormal} scales are subnormal, {whole} offsets whole, the offsets from {lo} to {hi}", scales.len());
    assert!(subnormal * 8 > scales.len() && whole * 20 < scales.len() && lo < -8.0 && hi > -7.0);
    // Most weights are not what they would be if the product were not rounded to BF16.
    let module = "model.language_model.layers.0.mlp.up_proj";
    let codes = ck.read(&format!("{module}.weight_packed")).unwrap();
    let halves = |part: &str| {
        ck.read(&format!("{module}.{part}"))
            .unwrap()
            .chunks(2)
            .map(|b| sparkplug_core::numerics::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect::<Vec<f32>>()
    };
    let (s, o) = (halves("weight_scale"), halves("weight_offset"));
    let exact = |i: usize| ((codes[i / 2] >> (4 * (i % 2)) & 15) as f32 + o[i / 256]) * s[i / 256];
    let rounded = (0..codes.len() * 2).filter(|&i| round_bf16(exact(i)) != exact(i)).count();
    assert!(rounded * 2 > codes.len() * 2, "{rounded} of {}", codes.len() * 2);
}

/// Muse-Glimmer-1.5-30B-INT4 with its drafter: what the artifact will weigh, from the parameters alone, next
/// to the sizes of the public files (docs/MUSE_W7.md §1).
#[test]
fn the_released_models_have_a_plan() {
    let config = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 202048, "max_position_embeddings": 1048576, "sliding_window": 2048,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "eos_token_id": 200001,
            "layer_types": (0..52).map(|i| if i % 4 == 3 { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
        }
    });
    let params = muse::canonical_from_config(&serde_json::to_vec(&config).unwrap(), None).unwrap();
    let drafter = json!({
        "kind": "dflash2", "n_layers": 5, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "hidden_dim": 19968, "norm_eps": 1e-5,
        "layer_windows": [2048, 2048, 2048, 2048, 2048], "target_layers": [1, 13, 25, 37, 49], "mask_token_id": 201818, "block_size": 16,
        "conv_taps": 2, "conv_groups": 416, "selector": {"rank": 256, "top_k": 16},
    });
    let model = dflash::Model { d: 6656, vocab: 202_048, layers: 52, head_dim: 128 };
    let drafter = dflash::Drafter::from_canonical(&Keys::of(&drafter, "drafter").unwrap(), model).unwrap();
    let dims = Dims::from_params(&params).unwrap();
    let (params, dims) = dflash::attach((params, dims), &drafter).unwrap();
    assert_eq!(Dims::from_params(&params).unwrap().dense.unwrap().drafter, Some(drafter));

    let list = tensors(&dims, RecipeId::PACKED_INT4, None, None).unwrap();
    let plan = Plan::layout(dims, RecipeId::PACKED_INT4, list, [params.len() as u64, 30 << 20, 4 << 20]);
    let sum = |f: &dyn Fn(&sparkplug_format::convert::Planned) -> bool| {
        let some = plan.tensors.iter().filter(|t| f(t));
        some.fold((0, 0), |(n, bytes), t| (n + 1, bytes + t.bytes))
    };
    let (model, drafter) = (sum(&|t| t.section != SecKey::Mtp), sum(&|t| t.section == SecKey::Mtp));
    // The language model's three shards hold 14,364,686,336 bytes. The artifact has 24 more for each row of the
    // table, its factor and the rest of a line, and the rotation of 64 pairs, and of none.
    assert_eq!(model, (52 * 7 + 4, 14_364_686_336 + 24 * 202_048 + 2 * 64 * 4));
    // The drafter's has 1,750,399,488; ten vectors of 128 factors are in FP32 here.
    assert_eq!(drafter, (5 + 9 * 5, 1_750_399_488 + 10 * 128 * 2));
    // What a token reads: every block, the norm at the end and the head.
    let read = sum(&|t| t.name.starts_with("blk.") || t.name == "head.lm" || t.name == "final.norm");
    assert_eq!(read, (52 * 7 + 2, 13_671_257_600));
}

/// The drafter's directory may be anywhere, and a relative path to the model's keeps its name.
#[test]
fn provenance_names_both_checkpoints() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, drafter): (PathBuf, PathBuf) = (
        fx::write_checkpoint(&dir.path().join("models"), SEED, Favourites::None, Form::Int4).unwrap(),
        fx::write_drafter(&dir.path().join("drafters"), SEED, Form::Int4).unwrap(),
    );
    let r = convert(&options(&ck, Some(&drafter), RecipeId::PACKED_INT4)).unwrap();
    let s = MemStore::open(&r.output).unwrap();
    let prov: Value = serde_json::from_slice(s.metadata(MetaKind::Provenance).unwrap()).unwrap();
    let names = |of: &str| (prov["sources"][of]["dir_name"].clone(), prov["sources"][of]["shards"].as_array().unwrap().len());
    assert_eq!((names("checkpoint"), names("drafter")), ((json!("tiny-muse-int4"), 2), (json!("tiny-dflash2-int4"), 1)));
}

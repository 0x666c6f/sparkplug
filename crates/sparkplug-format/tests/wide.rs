//! The wide fixtures: what a kernel sees of them is what it sees of the released models, and they are
//! whole, valid artifacts.
use std::collections::BTreeSet;

use serde_json::{json, Value};
use sparkplug_core::weights::{TensorFormat, TensorRole};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::inventory::{tensors, Planned};
use sparkplug_format::convert::{muse, qwen4, Dims};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, wide};
use sparkplug_format::{verify, FormatError};

const HYBRID: [RecipeId; 2] = [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4];
const QWEN4: [RecipeId; 3] = [RecipeId::FP8, RecipeId::NVFP4, RecipeId::INT4_FP8];
const MUSE: [RecipeId; 2] = [RecipeId::PACKED_INT4, RecipeId::INT4];

/// NemoChonk-Nano's parameters: those of the released file that the converter or the program reads.
fn nemochonk() -> Value {
    let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    json!({
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
        "max_position_embeddings": 1048576, "hybrid_layer_pattern": pattern, "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        "mtp": {"n_layers": 1},
    })
}

/// Qwen4-35B-A3B's, from its released configuration.
fn qwen4_35b() -> Value {
    let all: Value = serde_json::from_str(include_str!("data/qwen4_35b_a3b.json")).unwrap();
    let file = |name: &str| serde_json::to_vec(&all["Qwen/Qwen4-35B-A3B-FP8"][name]).unwrap();
    qwen4::Config::read(&file("config"), Some(&file("generation_config"))).unwrap().to_canonical()
}

/// [`muse_30b`] with its drafter's.
fn muse_30b_with_drafter() -> Value {
    let mut params = muse_30b();
    params["drafter"] = json!({
        "kind": "dflash2", "n_layers": 5, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "hidden_dim": 19968, "norm_eps": 1e-5,
        "layer_windows": [2048, 2048, 2048, 2048, 2048], "target_layers": [1, 13, 25, 37, 49], "mask_token_id": 201818, "block_size": 16,
        "conv_taps": 2, "conv_groups": 416, "selector": {"rank": 256, "top_k": 16},
    });
    params
}

/// Muse-Glimmer-1.5-30B's, from what its released configuration sets otherwise than the reference
/// implementation's defaults.
fn muse_30b() -> Value {
    let config = json!({"model_type": "muse_glimmer", "text_config": {
        "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "vocab_size": 202048, "max_position_embeddings": 1048576, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "eos_token_id": 200001,
    }});
    serde_json::from_slice(&muse::canonical_from_config(&serde_json::to_vec(&config).unwrap(), None).unwrap()).unwrap()
}

fn plan(params: &Value, recipe: RecipeId) -> Vec<Planned> {
    let dims = Dims::from_params(&serde_json::to_vec(params).unwrap()).unwrap();
    let shortlist = dims.is_hybrid().then_some(256);
    tensors(&dims, recipe, shortlist, None).unwrap()
}

/// The keys at which two parameter files differ: `moe.experts`.
fn differing(a: &Value, b: &Value) -> Vec<String> {
    let (Some(x), Some(y)) = (a.as_object(), b.as_object()) else { return if a == b { vec![] } else { vec![String::new()] } };
    let keys: BTreeSet<_> = x.keys().chain(y.keys()).collect();
    let mut at = vec![];
    for k in keys {
        at.extend(differing(&a[k], &b[k]).into_iter().map(|rest| format!("{k}.{rest}").trim_end_matches('.').to_string()));
    }
    at
}

/// Nothing that a kernel gets as an argument is another number than in the model.
#[test]
fn the_parameters_are_the_released_ones_but_for_what_is_cut() {
    // The totals that the format document gives (§8.4) hold this file's NemoChonk to the checkpoint.
    let dims = Dims::from_params(&serde_json::to_vec(&nemochonk()).unwrap()).unwrap();
    let list = tensors(&dims, RecipeId::W25_INT4_MXFP8, Some(44_800), None).unwrap();
    assert_eq!((list.len(), list.iter().map(|t| t.bytes).sum::<u64>()), (666, 31_754_837_438));

    assert_eq!(differing(&nemochonk(), &wide::nemochonk(wide::BLOCKS)), ["hybrid_layer_pattern", "moe.num_experts", "n_layers", "vocab_size"]);
    assert!(nemochonk()["hybrid_layer_pattern"].as_str().unwrap().contains(wide::EVERY_BLOCK));
    let ngram = ["block", "eos", "head_offsets", "head_rows", "multipliers", "table_rows"].map(|k| format!("ngram.{k}"));
    let mut cut: Vec<String> = ["bos_token_id", "eos_token_ids", "mixers", "moe.experts"].map(String::from).to_vec();
    cut.extend(ngram);
    cut.push("vocab_size".into());
    assert_eq!(differing(&qwen4_35b(), &wide::qwen4()), cut);
    let cut = ["block.layer_rotary", "block.layer_windows", "bos_token_id", "eos_token_ids", "n_layers", "vocab_size"];
    assert_eq!(differing(&muse_30b(), &wide::muse()), cut);
    let cut = ["layer_windows", "mask_token_id", "n_layers", "target_layers"];
    assert_eq!(differing(&muse_30b_with_drafter()["drafter"], &wide::muse_with_drafter()["drafter"]), cut);
}

/// Where the checkpoint is (`SPARKPLUG_NEMOCHONK_DIR`), its own file says so.
#[test]
fn nemochonks_parameters_are_the_checkpoints_if_present() {
    let path = std::env::var("SPARKPLUG_NEMOCHONK_DIR").unwrap_or_else(|_| "/path/to/nemochonk-nano".to_owned()) + "/params.json";
    let Ok(file) = std::fs::read(&path) else {
        eprintln!("skipped: {path} not present");
        return;
    };
    fn holds(released: &Value, ours: &Value) -> bool {
        ours.as_object().map_or(released == ours, |o| o.iter().all(|(k, v)| holds(&released[k], v)))
    }
    assert!(holds(&serde_json::from_slice(&file).unwrap(), &nemochonk()));
}

/// What a kernel is told of a tensor, by role: its format, its shape and the layout of a tile or a
/// record. Of the roles that have a row per token, per expert or per n-gram, without their number.
fn seen(params: &Value, recipe: RecipeId) -> BTreeSet<String> {
    use TensorRole::*;
    let cut = [
        EmbedTok,
        HeadInt4,
        HeadQ2Codes,
        HeadQ2Params,
        MtpDraftHead,
        MtpShortlistIds,
        MoeGate,
        MoeRouterBias,
        MoeExperts,
        NgramTable,
        DflashSelBefore,
        DflashSelAfter,
    ];
    let of = |t: &Planned| {
        let shape = if cut.contains(&t.role) { &t.shape[1..] } else { &t.shape[..] };
        let stride = if shape.is_empty() { 0 } else { t.stride };
        format!("{:?} {} {shape:?} {stride} {:?} {} {}", t.role, t.format.name(), t.sub_offsets, t.group, t.tile_rows)
    };
    plan(params, recipe).iter().map(of).collect()
}

#[test]
fn a_tile_and_a_record_are_the_released_models() {
    for recipe in HYBRID {
        let model = seen(&nemochonk(), recipe);
        assert_eq!(seen(&wide::nemochonk(wide::EVERY_BLOCK), recipe), model, "{}", recipe.name());
        // Two blocks lack the dense MLP alone.
        let two = seen(&wide::nemochonk(wide::BLOCKS), recipe);
        let missing: Vec<&str> = model.difference(&two).map(|s| s.split(' ').next().unwrap()).collect();
        assert!(two.is_subset(&model) && missing == ["MlpW1", "MlpW2"], "{}: {missing:?}", recipe.name());
    }
    for recipe in QWEN4 {
        assert_eq!(seen(&wide::qwen4(), recipe), seen(&qwen4_35b(), recipe), "{}", recipe.name());
    }
    for recipe in MUSE {
        assert_eq!(seen(&wide::muse(), recipe), seen(&muse_30b(), recipe), "{}", recipe.name());
    }
    // Of the drafter, the matrix that takes the outputs of five layers takes that of one.
    let (model, ours) = (seen(&muse_30b_with_drafter(), RecipeId::PACKED_INT4), seen(&wide::muse_with_drafter(), RecipeId::PACKED_INT4));
    let other = |a: &BTreeSet<String>, b: &BTreeSet<String>| a.difference(b).map(|s| s.split(' ').next().unwrap().to_string()).collect::<Vec<_>>();
    assert_eq!((other(&model, &ours), other(&ours, &model)), (vec!["DflashTapProj".into()], vec!["DflashTapProj".to_string()]));
}

/// The conditions under which the device takes its production kernels (`k03_linear.cu`,
/// `k06_experts.cu`), which the tiny fixture does not meet: the reason for these.
#[test]
fn the_shapes_meet_what_the_production_kernels_ask_for() {
    // `k_linear_u4` and `k_linear_u4_rows`: the scales and the zero points of a tile are whole lines.
    let by_lines = |t: &Planned| t.shape[1] / 32 % 16 == 0;
    // `k_expert_line`: groups of 64 to a row of `W1` and of `W2`. `k_expert_gemm`: whole blocks of 128.
    let line = |[_, n, k]: [u32; 3]| k / 64 >= 8 && k / 64 % 4 == 0 && n / 64 >= 8 && n / 64 % 16 == 0;
    let gemm = |[_, n, k]: [u32; 3]| n % 128 == 0 && k % 128 == 0;
    let met = |params: &Value, recipe: RecipeId| {
        let list = plan(params, recipe);
        let int4: Vec<bool> = list.iter().filter(|t| t.format == TensorFormat::Int4G32T16).map(by_lines).collect();
        let w25 = list.iter().find(|t| t.format == TensorFormat::W25Q2).map(|t| <[u32; 3]>::try_from(&t.shape[..]).unwrap());
        (int4.iter().all(|&m| m), int4.iter().any(|&m| m), w25.map(|s| (line(s), gemm(s))))
    };
    let tiny: Value = serde_json::from_str(&fixture::params_json()).unwrap();
    assert_eq!(met(&tiny, RecipeId::W25_INT4_MXFP8), (false, false, Some((false, false))));
    for pattern in [wide::BLOCKS, wide::EVERY_BLOCK] {
        assert_eq!(met(&wide::nemochonk(pattern), RecipeId::W25_INT4_MXFP8), (true, true, Some((true, true))));
    }
    assert_eq!(met(&wide::muse(), RecipeId::INT4), (true, true, None));
}

/// `verify`, on a file of these bytes.
fn verified(bytes: &[u8]) -> Result<usize, FormatError> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wide.splug");
    std::fs::write(&path, bytes).unwrap();
    verify(&path, None).map(|r| r.tensors)
}

fn verifies(params: &Value, recipe: RecipeId) -> Vec<u8> {
    let bytes = wide::artifact(params, recipe, 7).unwrap();
    assert_eq!(verified(&bytes).unwrap(), plan(params, recipe).len(), "{}", recipe.name());
    bytes
}

#[test]
fn nemochonks_verifies_in_both_recipes() {
    for recipe in HYBRID {
        verifies(&wide::nemochonk(wide::BLOCKS), recipe);
    }
}

#[test]
fn qwen4s_verifies_in_every_recipe() {
    for recipe in QWEN4 {
        verifies(&wide::qwen4(), recipe);
    }
}

/// Two layers of Muse-Glimmer are half a gigabyte, and tensors of this size go through `verify` in
/// pieces: it finds a scale that is not finite in the last tile of a matrix of many.
#[test]
fn muses_verifies_and_a_nan_in_its_last_tile_is_found() {
    let bytes = verifies(&wide::muse(), RecipeId::INT4);
    let mut p = Parts::of(&bytes).unwrap();
    drop(bytes);
    let (t, b) = p.tensor("blk.1.mlp.w1");
    let at = b.len() - t.stride_bytes as usize + t.sub_offsets[1] as usize;
    assert!(at > 32 << 20, "{at}");
    b[at..at + 2].fill(0xFF);
    let m = verified(&p.seal().unwrap()).unwrap_err().to_string();
    assert!(m.contains("blk.1.mlp.w1") && m.contains(&format!("byte {at}")), "{m}");
}

/// The same model from its INT4 release, with the drafter: 0.8 GB (819,658,816 bytes).
#[test]
fn muses_release_verifies_and_an_offset_that_is_infinite_is_found() {
    let bytes = verifies(&wide::muse_with_drafter(), RecipeId::PACKED_INT4);
    let mut p = Parts::of(&bytes).unwrap();
    drop(bytes);
    let (t, b) = p.tensor("dflash.0.mlp.w2");
    let at = b.len() - t.stride_bytes as usize + t.sub_offsets[2] as usize;
    b[at..at + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
    let m = verified(&p.seal().unwrap()).unwrap_err().to_string();
    assert!(m.contains("dflash.0.mlp.w2") && m.contains(&format!("byte {at}")), "{m}");
}

#[test]
fn the_seed_decides_every_weight() {
    let of = |seed: u64| wide::artifact(&wide::nemochonk("ME"), RecipeId::W25_INT4_MXFP8, seed).unwrap();
    let (a, b) = (of(3), of(4));
    assert!(a == of(3));
    let (a, b) = (Parts::of(&a).unwrap(), Parts::of(&b).unwrap());
    let same: Vec<&str> = a
        .sections
        .iter()
        .zip(&b.sections)
        .flat_map(|(a, b)| a.tensors.iter().zip(&b.tensors))
        .filter(|(a, b)| a.1 == b.1)
        .map(|(a, _)| a.0.name.as_str())
        .collect();
    // Which tokens are on the shortlist is no weight.
    assert_eq!(same, ["mtp.shortlist_ids"]);
}

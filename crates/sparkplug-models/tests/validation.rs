//! Starting on an artifact with a number in it that is wrong (`tests/inventory.rs` has those that lack a
//! tensor). The format holds the tensors of a file to the shapes that its parameters give, so it says nothing
//! about a parameter that is in no shape. Such a file verifies and opens. The program used to divide by the
//! number, to have a kernel fail every request, or to answer as another model than the file describes.
//!
//! What a file cannot be made to say to `MmapStore`, a store of another kind can: those tests go through
//! `MemStore`, which compares nothing with the parameters. A tensor of no rows is one of these, and so are end
//! tokens that are no list (`refused_past_the_format`): the converter makes no such file, and none opens.
mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use sparkplug_core::arch::{
    BoundArch, Drafter, GridBitmap, HeadMode, Limits, ModelArch, PrefillPass, PrefillRows, ScratchMap, StepPart, StepShape, WindowLimits,
};
use sparkplug_core::backend::{Backend, Buf, MemClass};
use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::RecipeId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{MetaKind, TensorDesc, WeightStore};
use sparkplug_format::fixture::dense::Variant;
use sparkplug_format::fixture::muse_packed::{self, Favourites};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{params_json, wide};
use sparkplug_format::tables::SectionKind;
use sparkplug_format::{verify, FormatError, MemStore, MmapStore, ResidencyPolicy};
use sparkplug_models::{arch_with_window, model_from_store, DenseDims, HybridArch, Routing};
use tempfile::TempDir;

const HYBRID: RecipeId = RecipeId::W25_INT4_MXFP8;

fn file(bytes: &[u8]) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.splug");
    std::fs::write(&path, bytes).unwrap();
    (dir, path)
}

/// What starting on a file says, as `serve` does it. The file itself is one that opens.
fn start(path: &Path, router: &RouterConfig) -> Result<Arc<dyn ModelArch>, String> {
    let store = MmapStore::open(path, ResidencyPolicy::Auto).unwrap();
    model_from_store(&store, router).map_err(|e| e.to_string())
}

/// Starts on a whole artifact of `params`, in which `verify` finds nothing wrong.
fn made_of(params: &Value, recipe: RecipeId, router: &RouterConfig) -> Result<Arc<dyn ModelArch>, String> {
    let (_dir, path) = file(&wide::artifact(params, recipe, 7).unwrap());
    verify(&path, None).unwrap();
    start(&path, router)
}

/// `params` with another value at `at`; `null` is as good as none.
fn with(params: &Value, at: &str, value: &Value) -> Value {
    let mut params = params.clone();
    *params.pointer_mut(at).unwrap() = value.clone();
    params
}

/// Every artifact of `params` with one of the changes is refused, with the words that go with it.
fn refused_by_name(params: &Value, recipe: RecipeId, changes: &[(&str, Value, &str)]) {
    let started = changes.iter().filter_map(|(at, value, says)| match made_of(&with(params, at, value), recipe, &RouterConfig::default()) {
        Err(e) if e.contains(says) => None,
        said => Some(format!("{at} = {value}, expected `{says}`: {:?}", said.map(|a| a.spec().clone()))),
    });
    let started: Vec<String> = started.collect();
    assert!(started.is_empty(), "{started:#?}");
}

/// What the format refuses for itself, the model has to refuse as well: not every store is a file. For each change
/// the converter's inventory has no artifact of such parameters and a file that has them neither verifies nor opens,
/// both with the format's words; and the model that is given them all the same refuses them by name, with its own.
fn refused_past_the_format(params: &Value, recipe: RecipeId, changes: &[(&str, Value, &str, &str)]) {
    let good = wide::artifact(params, recipe, 7).unwrap();
    for (at, value, says, format_says) in changes {
        let what = format!("{at} = {value}");
        let made = wide::artifact(&with(params, at, value), recipe, 7).map(|_| ());
        assert!(matches!(&made, Err(FormatError::Inventory(m)) if m.contains(format_says)), "{what}, expected `{format_says}`: {made:?}");
        let store = reparametrised(Parts::of(&good).unwrap(), |p| *p.pointer_mut(at).unwrap() = value.clone());
        let (_dir, path) = file(store.bytes());
        for opened in [verify(&path, None).map(|_| ()), MmapStore::open(&path, ResidencyPolicy::Auto).map(|_| ())] {
            assert!(matches!(&opened, Err(FormatError::Invalid(m)) if m.contains(format_says)), "{what}, expected `{format_says}`: {opened:?}");
        }
        let said = model_from_store(&store, &RouterConfig::default()).map(|a| a.spec().clone()).map_err(|e| e.to_string());
        assert!(matches!(&said, Err(e) if e.contains(says)), "{what}, expected `{says}`: {said:?}");
    }
}

fn hybrid() -> Value {
    serde_json::from_str(&params_json()).unwrap()
}

/// The canonical parameters of the tiny dense model.
fn dense() -> Value {
    let store = MemStore::from_bytes(&common::dense_artifact(Variant::HF)).unwrap();
    serde_json::from_slice(store.metadata(MetaKind::Params).unwrap()).unwrap()
}

/// The converter reads none of the first four, and the two of the GDP mixer are rows of tensors that have others.
/// The last three are a tensor of no rows, which the converter refuses by the tensor's name: the model says which
/// number it was.
#[test]
fn a_size_the_hybrid_cannot_run_with_is_refused_by_its_name() {
    refused_by_name(
        &hybrid(),
        HYBRID,
        &[
            // `bind` divided by it, on the engine's thread.
            ("/moe/num_experts_per_tok", json!(0), "moe.num_experts_per_tok is 0"),
            ("/moe/num_experts_per_tok", json!(9), "9 of 8 experts"),
            ("/moe/num_experts_per_tok", json!(200_000_000), "200000000 of 8 experts"),
            ("/dsa/topk", json!(0), "dsa.topk is 0"),
            ("/gdp/qk_head_dim", json!(0), "gdp.qk_head_dim is 0"),
            ("/gdp/num_householder", json!(0), "gdp.num_householder is 0"),
        ],
    );
    refused_past_the_format(
        &hybrid(),
        HYBRID,
        &[
            ("/dsa/n_heads", json!(0), "dsa.n_heads is 0", "blk.1.dsa.indexer.wq_b: a side of [0, 64] is 0"),
            ("/dsa/head_dim", json!(0), "dsa.head_dim is 0", "blk.1.dsa.indexer.wq_b: a side of [0, 64] is 0"),
            ("/moe/num_experts", json!(0), "moe.num_experts is 0", "blk.1.moe.gate: a side of [0, 64] is 0"),
        ],
    );
    // The converter makes no file that has a 0 in one of these. A store can say so all the same.
    for name in ["dim", "vocab_size", "hidden_dim", "n_heads", "head_dim", "gdp.n_qk_heads", "gdp.v_head_dim", "moe.expert_hidden_dim", "moe.expert_latent_dim"]
    {
        let store = reparametrised(Parts::of(common::artifact(HYBRID)).unwrap(), |p| {
            *p.pointer_mut(&format!("/{}", name.replace('.', "/"))).unwrap() = json!(0);
            // The other heads of the mixer have to be as many.
            if name == "gdp.n_qk_heads" {
                p["gdp"]["n_v_heads"] = json!(0);
            }
        });
        let said = model_from_store(&store, &RouterConfig::default()).map(|a| a.spec().clone());
        assert!(matches!(&said, Err(ArchError::BadShape(m)) if m.ends_with(&format!(": {name} is 0"))), "{name}: {said:?}");
    }
}

/// They scale and divide every activation, and no tensor shows them. One that was not a number was as good
/// as none, and the model ran with the default.
#[test]
fn a_scale_the_hybrid_cannot_run_with_is_refused_by_its_name() {
    let mut changes = vec![];
    for (at, name) in
        [("/norm_eps", "norm_eps"), ("/squared_relu_tanh_clamp_scale", "squared_relu_tanh_clamp_scale"), ("/moe/routed_scale", "moe.routed_scale")]
    {
        // The last two are numbers, and in FP32 they are infinite and zero.
        for value in [json!(0.0), json!(-1.0), json!("8"), json!([8]), json!(1e300), json!(1e-60)] {
            changes.push((at, value, name));
        }
    }
    for value in [json!(0), json!(-1), json!(0.5), json!("4096")] {
        changes.push(("/max_position_embeddings", value, "max_position_embeddings"));
    }
    refused_by_name(&hybrid(), HYBRID, &changes);
}

/// What a file may leave out has the default it had, and so has a `null`. A context may be written as any number:
/// `4096.0` used to be no number at all, and the model was served over 524,288 positions.
#[test]
fn what_the_hybrid_may_leave_out_has_its_default() {
    let good = hybrid();
    let context = |params: &Value| made_of(params, HYBRID, &RouterConfig::default()).unwrap().spec().max_context;
    assert_eq!(context(&good), 4096);
    assert_eq!(context(&with(&good, "/max_position_embeddings", &json!(4096.0))), 4096);
    assert_eq!(context(&with(&good, "/max_position_embeddings", &Value::Null)), 524_288);
    assert_eq!(context(&with(&good, "/max_position_embeddings", &json!(524_352))), 524_352);
    assert_eq!(context(&with(&good, "/max_position_embeddings", &json!(1u64 << 40))), 1_048_576);
    let mut bare = good.clone();
    for key in ["norm_eps", "squared_relu_tanh_clamp_scale", "max_position_embeddings"] {
        bare.as_object_mut().unwrap().remove(key);
        assert!(made_of(&with(&good, &format!("/{key}"), &Value::Null), HYBRID, &RouterConfig::default()).is_ok(), "{key}");
    }
    bare["moe"].as_object_mut().unwrap().remove("routed_scale");
    assert_eq!(context(&bare), 524_288);
}

/// Of the parts that a model does not have, the file has to name the sizes all the same. They may be 0.
#[test]
fn a_part_the_hybrid_does_not_have_may_be_of_no_size() {
    let mut params = hybrid();
    params["hybrid_layer_pattern"] = json!("*-*-");
    params["mtp"]["n_layers"] = json!(0);
    for part in ["moe", "gdp"] {
        params[part].as_object_mut().unwrap().values_mut().for_each(|size| *size = json!(0));
    }
    assert_eq!(made_of(&params, HYBRID, &RouterConfig::default()).unwrap().spec().n_blocks, 2);
}

#[test]
fn the_last_score_of_a_full_group_fits_the_native_window() {
    let params = with(&hybrid(), "/max_position_embeddings", &json!(1_048_576));
    let arch = made_of(&params, HYBRID, &RouterConfig::default()).unwrap();
    assert_eq!(arch.spec().max_context, 1_048_576);
    for max_context in [524_288, 524_352, 1_048_576] {
        let limits = Limits { max_prefill_rows: 8192, max_step_rows: 8, max_step_entries: 16, max_program_rows: 32, max_context };
        let bytes = arch.scratch_plan(&limits).buffers.into_iter().find(|b| b.0 == "idx_scores").unwrap().1;
        let last = 255u32.checked_mul(max_context).unwrap().checked_add(max_context - 1).unwrap();
        assert_eq!(bytes, u64::from(last + 1) * 4);
        assert_eq!(u32::try_from(bytes / (256 * 4)), Ok(max_context));
    }
}

/// A selection has no more positions than there are, and the scratch for it no more room.
#[test]
fn a_budget_beyond_the_context_takes_no_more_scratch_than_the_context() {
    let limits = Limits { max_prefill_rows: 64, max_step_rows: 3, max_step_entries: 1, max_program_rows: 3, max_context: 256 };
    let plan = |topk: u32| made_of(&with(&hybrid(), "/dsa/topk", &json!(topk)), HYBRID, &RouterConfig::default()).unwrap().scratch_plan(&limits);
    let all = plan(4096);
    assert_eq!(plan(u32::MAX), all, "nothing here is allocated: it was 1.39 TB");
    assert!(plan(16).total() < all.total());
}

/// The kernel is told in 32 bits how many floats the partial sums of the attention have. Heads and head size of a
/// width that is counted, and a selection that is as long as the longest context, multiply to more: 4,362,076,160
/// were bound as 67,108,864, with 16 GiB of memory behind them.
#[test]
fn partial_sums_that_32_bits_do_not_count_are_refused() {
    let params = |heads: u32, topk: u32| {
        let mut p = hybrid();
        (p["n_heads"], p["head_dim"], p["dsa"]["topk"], p["max_position_embeddings"]) = (json!(heads), json!(128), json!(topk), json!(524_288));
        p
    };
    let limits = Limits { max_prefill_rows: 1, max_step_rows: 3, max_step_entries: 16, max_program_rows: 32, max_context: 64 };
    for (heads, topk) in [(63, 524_288), (64, 500_000)] {
        let arch = made_of(&params(heads, topk), HYBRID, &RouterConfig::default()).unwrap();
        let parts = arch.scratch_plan(&limits).buffers.into_iter().find(|b| b.0 == "attn_parts").unwrap().1;
        assert!(parts / 4 <= u64::from(u32::MAX), "{heads} heads, {topk} positions: {parts} bytes");
    }
    let native = with(&params(32, 1_048_576), "/max_position_embeddings", &json!(1_048_576));
    let said = made_of(&native, HYBRID, &RouterConfig::default()).map(|a| a.spec().clone());
    assert!(matches!(&said, Err(e) if e.contains("[32, 128, 1048576]") && e.contains("more than this runtime counts")), "{said:?}");
    let said = made_of(&params(64, 524_288), HYBRID, &RouterConfig::default()).map(|a| a.spec().clone());
    assert!(
        matches!(&said, Err(e) if e.contains("n_heads, head_dim and dsa.topk [64, 128, 524288]") && e.contains("more than this runtime counts")),
        "{said:?}"
    );
}

/// The draft head's row `i` is the token `shortlist[i]`. The drafts of a list that names no token of the model
/// went into the next window: K01 fails there, or takes zeros for the embedding.
#[test]
fn a_shortlist_past_the_vocabulary_is_refused() {
    for recipe in [HYBRID, RecipeId::MXFP4] {
        let edited = |last: u32| {
            let mut parts = Parts::of(common::artifact(recipe)).unwrap();
            let ids = &mut parts.tensor("mtp.shortlist_ids").1;
            let at = ids.len() - 4;
            ids[at..].copy_from_slice(&last.to_le_bytes());
            file(&parts.seal().unwrap())
        };
        let (_dir, path) = edited(511);
        assert!(start(&path, &RouterConfig::default()).is_ok());
        for id in [512, u32::MAX] {
            let (_dir, path) = edited(id);
            // Whoever verifies the file is told as much. Opening it does not read the list.
            assert!(matches!(verify(&path, None), Err(FormatError::Invalid(_))));
            let e = start(&path, &RouterConfig::default()).map(|a| a.spec().clone()).unwrap_err();
            assert!(e.contains(&format!("token {id} of a vocabulary of 512")), "{e}");
        }
    }
}

/// `--router-cum-mass` and `--router-min-k` are any two numbers. Not-a-number is below no mass and above none: K05 kept
/// `min_k` routes of each row, and nobody was told that the answers are not the recipe's.
#[test]
fn a_router_that_keeps_no_route_or_cuts_at_no_number_is_refused() {
    let mut params = hybrid();
    params["sparkplug_arch"] = json!("nemochonk_nano");
    let (_dir, path) = file(&wide::artifact(&params, HYBRID, 7).unwrap());
    let router = |min_k, cum_mass| RouterConfig { min_k, cum_mass, ..Default::default() };
    for (min_k, cum_mass) in [(6, f32::NAN), (0, f32::NAN), (0, 0.0), (0, -1.0), (0, f32::NEG_INFINITY)] {
        let said = start(&path, &router(min_k, cum_mass)).map(|a| a.spec().clone());
        assert!(matches!(&said, Err(e) if e.contains("router")), "min_k {min_k}, cum_mass {cum_mass}: {said:?}");
        // Whoever does not prune has no use for either.
        assert!(start(&path, &RouterConfig { pruning: false, ..router(min_k, cum_mass) }).is_ok());
    }
    // The first route has no mass before it; a mass of nothing leaves the `min_k` best; and from 1 on, all are kept.
    for (min_k, cum_mass) in [(6, 0.9), (0, 0.5), (1, 0.0), (2, -1.0), (0, 1.0), (0, f32::INFINITY)] {
        assert!(start(&path, &router(min_k, cum_mass)).is_ok(), "min_k {min_k}, cum_mass {cum_mass}");
    }
}

/// Of canonical parameters (WEIGHT_FORMAT.md §5.1) the converter takes any finite `norm_eps` and a context of nothing.
/// End tokens that are no list, and a layout of the rotation that is no string, it refuses as the model does.
#[test]
fn a_number_the_dense_model_cannot_run_with_is_refused_by_its_name() {
    let mut params = dense();
    // A file may leave out its special tokens. An end token outside a list was as good as left out, and generation
    // ran on past it.
    for key in ["eos_token_ids", "bos_token_id"] {
        params[key] = Value::Null;
    }
    // The format refuses these itself now, before an artifact of them is made; the model still refuses them, by name.
    let fp32 = "`norm_eps` is ";
    refused_past_the_format(
        &params,
        RecipeId::INT4,
        &[
            ("/norm_eps", json!(0.0), "norm_eps is 0.0", fp32),
            ("/norm_eps", json!(-1.0), "norm_eps is -1.0", fp32),
            ("/norm_eps", json!(1e300), "norm_eps is 1e+300", fp32),
            ("/norm_eps", json!(1e-60), "norm_eps is ", fp32),
            ("/max_position_embeddings", json!(0), "max_position_embeddings is 0", "a context of 0 tokens"),
            ("/eos_token_ids", json!(7), "eos_token_ids is 7", "params.json: `eos_token_ids` is 7, expected a list"),
            ("/eos_token_ids", json!("2"), "eos_token_ids is ", "params.json: `eos_token_ids` is \"2\", expected a list"),
            ("/rope_layout", json!(["interleaved"]), "rope_layout [", "params.json: `rope_layout` is [\"interleaved\"], expected a string"),
        ],
    );
    assert!(made_of(&params, RecipeId::INT4, &RouterConfig::default()).is_ok());
}

/// The artifact with other parameters than those it was made of.
fn reparametrised(mut parts: Parts, edit: impl FnOnce(&mut Value)) -> MemStore {
    let (_, blob) = parts.meta.iter_mut().find(|(kind, _)| *kind == SectionKind::MetaParams).unwrap();
    let mut params: Value = serde_json::from_slice(blob).unwrap();
    edit(&mut params);
    *blob = params.to_string().into_bytes();
    MemStore::from_bytes(&parts.seal().unwrap()).unwrap()
}

/// Rows, columns and bytes of state are counted in 32 bits. What does not fit them is no model, and no reason to
/// panic, or to go on with what is left of the number.
#[test]
fn sizes_that_leave_32_bits_are_refused() {
    let said = |bytes: &[u8], at: &str, n: u32| {
        let store = reparametrised(Parts::of(bytes).unwrap(), |p| *p.pointer_mut(at).unwrap() = json!(n));
        model_from_store(&store, &RouterConfig::default()).map(|a| a.spec().clone()).unwrap_err()
    };
    let of_hybrid = ["/dim", "/n_heads", "/head_dim", "/dsa/n_heads", "/dsa/head_dim", "/gdp/qk_head_dim", "/gdp/num_householder"];
    for at in of_hybrid {
        for n in [u32::MAX, 1 << 30] {
            assert!(matches!(said(common::artifact(HYBRID), at, n), ArchError::BadShape(m) if m.contains("params.json")), "{at} = {n}");
        }
    }
    // As many heads as leave the 4 rows of 32 that the tensors have, if the count wraps.
    assert!(matches!(said(common::artifact(HYBRID), "/n_heads", (1 << 27) + 2), ArchError::BadShape(m) if m.contains("params.json")));
    let bytes = common::dense_artifact(Variant::HF);
    for (at, n) in [("/dim", u32::MAX), ("/dim", 0), ("/hidden_dim", 0), ("/n_heads", u32::MAX - 1), ("/head_dim", u32::MAX - 1), ("/head_dim", 1 << 30)] {
        assert!(matches!(said(&bytes, at, n), ArchError::BadShape(m) if m.contains("params.json")), "{at} = {n}");
    }
    // Each of these is within bounds. Together they are a KV row of 8.6 GB.
    let long = with(&with(&dense(), "/n_layers", &json!(65_535)), "/head_dim", &json!(16_384));
    let said = DenseDims::from_params(long.to_string().as_bytes());
    assert!(matches!(&said, Err(ArchError::BadShape(m)) if m.contains("n_layers, n_kv_heads and head_dim")), "{said:?}");
}

/// A part that a model does not have may be of no size, and then no product showed how large its other sizes are. The
/// bytes of a KV row, of an indexer key and of a mixer's state are counted all the same.
#[test]
fn a_part_the_hybrid_does_not_have_is_of_no_size_that_leaves_32_bits() {
    let mut params = hybrid();
    params["mtp"]["n_layers"] = json!(0);
    for (pattern, none, large, says) in [
        ("M-", "/n_heads", "/head_dim", "n_heads and head_dim"),
        ("M-", "/dsa/n_heads", "/dsa/head_dim", "dsa.n_heads and dsa.head_dim"),
        ("*-", "/gdp/num_householder", "/gdp/qk_head_dim", "gdp.n_qk_heads"),
    ] {
        (params["hybrid_layer_pattern"], params["n_layers"]) = (json!(pattern), json!(pattern.len()));
        let sized = |size: u32| made_of(&with(&with(&params, none, &json!(0)), large, &json!(size)), HYBRID, &RouterConfig::default());
        let said = sized(u32::MAX).map(|arch| arch.state_geometry());
        assert!(matches!(&said, Err(e) if e.contains(says)), "{large}: {said:?}");
        assert!(sized(64).is_ok(), "{large}");
    }
}

/// The groups of a pass have 32 places for each expert and one for each route of its 8,192 rows.
#[test]
fn more_experts_or_routes_than_a_pass_can_count_are_refused() {
    let limits = Limits { max_prefill_rows: 8192, max_step_rows: 3, max_step_entries: 1, max_program_rows: 3, max_context: 256 };
    let said = |experts: u32, top_k: u32| {
        let store = reparametrised(Parts::of(common::artifact(HYBRID)).unwrap(), |p| {
            (p["moe"]["num_experts"], p["moe"]["num_experts_per_tok"]) = (json!(experts), json!(top_k));
        });
        model_from_store(&store, &RouterConfig::default()).map(|a| a.spec().clone()).unwrap_err().to_string()
    };
    for (experts, top_k) in [(1 << 27, 8), (u32::MAX, 8), (1 << 19, 1 << 19)] {
        let e = said(experts, top_k);
        assert!(e.contains("params.json: moe.num_experts"), "{experts} experts, {top_k} for a token: {e}");
    }
    // The most that is let through: the artifact lacks such tensors, and the plan can be counted.
    let (experts, top_k) = ((1 << 26) - 1, (1 << 18) - 1);
    assert!(said(experts, top_k).contains("MoeGate"), "{}", said(experts, top_k));
    let mut arch = HybridArch::from_store(&MemStore::from_bytes(common::artifact(HYBRID)).unwrap(), Routing::unpruned()).unwrap();
    (arch.dims.experts, arch.dims.top_k) = (experts, top_k);
    assert!(arch.scratch_plan(&limits).total() > 0);
}

/// A tensor names its layer in 16 bits. A model of 65,539 layers used to run as the three that its artifact has,
/// over KV rows for all of them.
#[test]
fn a_model_of_more_layers_than_tensors_can_name_is_no_smaller_model() {
    for layers in [65_536, 65_539, u32::MAX] {
        let store = reparametrised(Parts::of(&common::dense_artifact(Variant::HF)).unwrap(), |p| p["n_layers"] = json!(layers));
        let e = model_from_store(&store, &RouterConfig::default()).map(|a| a.spec().clone()).unwrap_err().to_string();
        assert!(e.contains(&format!("{layers} layers")), "{e}");
    }
    let most = with(&dense(), "/n_layers", &json!(65_535));
    assert_eq!(DenseDims::from_params(most.to_string().as_bytes()).unwrap().layers, 65_535);
}

const LIMITS: Limits = Limits { max_prefill_rows: 64, max_step_rows: 12, max_step_entries: 1, max_program_rows: 12, max_context: 256 };

/// The program over scratch that is nowhere: what it launches is written down and not run.
fn on_paper(store: &dyn WeightStore, arch: &dyn ModelArch) -> Result<Box<dyn BoundArch>, ArchError> {
    let (mut scratch, mut dev) = (ScratchMap::default(), 1 << 40);
    for (name, bytes) in arch.scratch_plan(&LIMITS).buffers {
        scratch.buffers.insert(name, Buf { dev, bytes, class: MemClass::Scratch });
        dev += bytes.next_multiple_of(256);
    }
    arch.bind(store, &scratch, store.recipe())
}

fn paper() -> ReferenceBackend {
    let mut paper = ReferenceBackend::new();
    paper.begin_graph().unwrap();
    paper
}

/// A launch has the address of a tensor, its shape and its strides, and reads what they say. So they have to be
/// those of the format for this shape: `MmapStore` compares them when it opens a file, and `bind` for every store.
#[test]
fn a_tensor_that_is_laid_out_for_another_shape_is_not_bound() {
    type Edit = fn(&mut TensorDesc, &mut Vec<u8>);
    // Half of the values: the host read past the end of the first, a launch would read on into the next tensor.
    let short: Edit = |d, b| {
        b.truncate(b.len() / 2);
        d.bytes = b.len() as u64;
    };
    // Tiles twice as far apart, as an index allows.
    let wide: Edit = |d, b| {
        *b = b.chunks(d.stride_bytes as usize).flat_map(|tile| [tile, tile].concat()).collect();
        (d.stride_bytes, d.bytes) = (2 * d.stride_bytes, b.len() as u64);
    };
    // The second matrix of an expert where its first one is.
    let folded: Edit = |d, _| d.sub_offsets = [0; 4];
    let bind = |store: &MemStore| on_paper(store, model_from_store(store, &RouterConfig::default())?.as_ref()).map(|_| ());
    let dir = tempfile::tempdir().unwrap();
    let packed = std::fs::read(muse_packed::build_artifact(dir.path(), 7, Favourites::None, true).unwrap().1.output).unwrap();
    let (w25, mxfp4, dense) = (common::artifact(HYBRID).to_vec(), common::artifact(RecipeId::MXFP4).to_vec(), common::dense_artifact(Variant::HF));
    let hybrid: [(&str, Edit); 10] = [
        ("blk.0.mixer_logits", short),
        ("blk.0.mixer_norm", short),
        ("blk.1.moe.router_biases", short),
        ("blk.1.dsa.qkv_proj", wide),
        ("blk.1.moe.experts", wide),
        ("blk.1.moe.experts", folded),
        ("embed.tok", short),
        ("head.lm", wide),
        ("head.q2.codes", short),
        ("head.q2.params", short),
    ];
    let of_dense: [(&str, Edit); 3] = [("rope.inv_freq", short), ("final.norm", short), ("blk.2.mlp.w1", wide)];
    let of_packed: [(&str, Edit); 3] = [("embed.tok", wide), ("head.lm", wide), ("dflash.0.attn.qkv", wide)];
    for (which, bytes, edits) in
        [("w25", w25, &hybrid[..]), ("mxfp4", mxfp4, &hybrid[..]), ("dense", dense.clone(), &of_dense[..]), ("packed", packed, &of_packed[..])]
    {
        assert_eq!(bind(&MemStore::from_bytes(&bytes).unwrap()), Ok(()), "{which}");
        for &(name, edit) in edits {
            let mut parts = Parts::of(&bytes).unwrap();
            let (d, b) = parts.tensor(name);
            edit(d, b);
            let said = bind(&MemStore::from_bytes(&parts.seal().unwrap()).unwrap());
            assert!(matches!(said, Err(ArchError::BadShape(_))), "{which}, {name}: {said:?}");
        }
    }
    // A matrix of 144 columns in groups of 32 has as many bytes as one of 128, and the last 16 are in none.
    let mut parts = Parts::of(&dense).unwrap();
    for l in 0..3 {
        for name in ["w1", "w3"] {
            let (d, b) = parts.tensor(&format!("blk.{l}.mlp.{name}"));
            b.extend_from_within(..d.stride_bytes as usize);
            (d.shape[0], d.bytes) = (144, b.len() as u64);
        }
        parts.tensor(&format!("blk.{l}.mlp.w2")).0.shape[1] = 144;
    }
    let said = bind(&reparametrised(parts, |p| p["hidden_dim"] = json!(144)));
    assert!(matches!(&said, Err(ArchError::BadShape(m)) if m.contains("MlpW2")), "{said:?}");
}

/// The control block has 8 places for the tokens of a window, however long the state ring is. A ninth was written over
/// the slot of the first row.
#[test]
fn a_window_ends_where_the_control_block_does() {
    let store = MemStore::from_bytes(common::artifact(HYBRID)).unwrap();
    let step = |ring_entries, k, drafter| {
        let arch = arch_with_window(&store, &RouterConfig::default(), WindowLimits { max_k: 2, ring_entries }).unwrap();
        let shape = StepShape { entries: 1, k, head: HeadMode::Full, part: StepPart::Whole, drafter };
        on_paper(&store, arch.as_ref()).unwrap().emit_step(shape, &mut paper()).map_err(|e| e.to_string())
    };
    assert_eq!((step(12, 7, Drafter::Draft(7)), step(4, 2, Drafter::Draft(2))), (Ok(()), Ok(())));
    for (ring_entries, k, drafter, most) in [
        (12, 0, Drafter::Draft(8), 7),
        (12, 8, Drafter::Off, 7),
        (12, 0, Drafter::Draft(u8::MAX), 7),
        (4, 0, Drafter::Draft(3), 2),
        (4, 3, Drafter::Off, 2),
        // A ring that has no room for a row beside the state before it.
        (1, 0, Drafter::Off, 0),
    ] {
        let said = step(ring_entries, k, drafter);
        assert!(matches!(&said, Err(e) if e.contains(&format!("at most {most}"))), "{ring_entries} entries, K = {k}, {drafter:?}: {said:?}");
    }
}

/// Both programs hold a step to the rows their scratch has. A prefill pass of one row too many wrote into the
/// buffers behind its own.
#[test]
fn a_program_of_more_rows_than_the_scratch_or_of_none_is_refused() {
    let segment = |start, len| PrefillRows { start, len, checkpoints: GridBitmap::default(), ring_in: 0, ring_out: 1, mtp: false };
    for bytes in [common::artifact(HYBRID).to_vec(), common::dense_artifact(Variant::HF)] {
        let store = MemStore::from_bytes(&bytes).unwrap();
        let arch = model_from_store(&store, &RouterConfig::default()).unwrap();
        let (bound, name) = (on_paper(&store, arch.as_ref()).unwrap(), arch.spec().name);
        let pass = |prompts: &[PrefillRows]| bound.emit_prefill_pass(PrefillPass::new(prompts).unwrap(), &mut paper()).map_err(|e| e.to_string());
        assert_eq!((pass(&[segment(0, 64)]), pass(&[segment(0, 40), segment(7, 24)])), (Ok(()), Ok(())), "{name}");
        for said in
            [pass(&[segment(0, 65)]), pass(&[segment(0, 40), segment(7, 25)]), bound.emit_prefill(segment(0, 65), &mut paper()).map_err(|e| e.to_string())]
        {
            assert!(matches!(&said, Err(e) if e.contains("65 rows")), "{name}: {said:?}");
        }
        let nobody = StepShape { entries: 0, k: 0, head: HeadMode::Full, part: StepPart::Whole, drafter: Drafter::Off };
        assert!(matches!(bound.emit_step(nobody, &mut paper()), Err(ArchError::Unsupported(_))), "{name}: a step of no slots");
    }
}

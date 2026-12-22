//! An artifact that lacks a tensor (WEIGHT_FORMAT.md §9 rule 8) through the binary, and the reason the
//! check at open is enough for the engine: the inventory it uses covers what the architecture requires.
mod common;

use common::{code, fixture, run, s, stderr};
use sparkplug_core::arch::ModelArch;
use sparkplug_core::weights::{MetaKind, WeightStore, LAYER_GLOBAL};
use sparkplug_core::RecipeId;
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::fixture::{build_artifact, Unsealed, SHORTLIST};
use sparkplug_format::MemStore;
use sparkplug_models::hybrid::{HybridArch, Routing};

#[test]
fn an_artifact_that_lacks_a_tensor_neither_runs_nor_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("incomplete.splug");
    // Without this one the engine served a model of one block.
    let mut u = Unsealed::read(&fixture().artifact).unwrap();
    u.remove("blk.1.mixer_norm");
    std::fs::write(&p, u.seal()).unwrap();
    for (args, exit) in [
        (&["run", s(&p), "-p", "x", "--backend", "reference"][..], 3),
        (&["serve", s(&p), "--port", "0", "--backend", "reference"], 3),
        (&["convert", "--verify", s(&p)], 8),
    ] {
        let o = run(args);
        assert_eq!(code(&o), exit, "{args:?}: {}", stderr(&o));
        assert!(stderr(&o).contains("tensors missing: blk.1.mixer_norm"), "{args:?}: {}", stderr(&o));
    }
}

#[test]
fn the_inventory_covers_what_the_architecture_requires() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let dir = tempfile::tempdir().unwrap();
        let store = MemStore::open(&build_artifact(dir.path(), 7, recipe).unwrap().1.output).unwrap();
        let required = HybridArch::from_store(&store, Routing::unpruned()).unwrap().required_tensors(recipe);
        let dims = Dims::from_params(store.metadata(MetaKind::Params).unwrap()).unwrap();
        let planned = tensors(&dims, recipe, Some(SHORTLIST as u64), None).unwrap();
        for r in &required {
            let p = planned.iter().find(|p| p.role == r.role && p.layer == r.layer.unwrap_or(LAYER_GLOBAL));
            assert!(p.is_some_and(|p| p.format == r.format && p.shape == r.shape), "{}: {r:?} against {p:?}", recipe.name());
        }
        // And the other way: the converter writes nothing the engine has no use for.
        assert_eq!(required.len(), planned.len(), "{}", recipe.name());
    }
}

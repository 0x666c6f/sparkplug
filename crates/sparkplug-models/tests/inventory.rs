//! Opening an artifact that lacks a tensor (P2-13 of the W4 review). The block structure used to be
//! read off the tensors that were there, so an artifact without `blk.1.mixer_norm` was a model of
//! one block fewer, and one without `mtp.dsa.indexer.norms` a model that never speculated: other
//! tokens, no error. The structure comes from the parameters, and every tensor they call for has to
//! be there in the format and shape the program reads.
//!
//! Every kind of artifact goes through the two checks a deployment has: `verify`, which reads the
//! file whole and wants each weight finite, and starting on it, which reads its index and wants each
//! tensor there, in its shape.
mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use common::dense::logprobs;
use serde_json::json;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::RecipeId;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, HostStatePool, PoolConfig, WeightError};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::fixture::dense::Variant;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{muse, muse_packed, qwen4, wide};
use sparkplug_format::{verify, FormatError, MemStore, MmapStore, ResidencyPolicy};
use sparkplug_models::{model_from_store, FfnKind, HybridArch, MixerKind, Routing};

/// Every kind of artifact, as its converter writes it, with the blocks its model has and the drafts
/// it can take: both recipes of the hybrid, the dense model, Muse-Glimmer's in this engine's codes and
/// as released with a drafter, and Qwen4 MoE's as Qwen and as NVIDIA released it.
fn converted() -> Vec<(&'static str, Vec<u8>, (u16, u8))> {
    let dir = tempfile::tempdir().unwrap();
    let read = |p: &Path| std::fs::read(p).unwrap();
    let muse = read(&muse::build_artifact(&dir.path().join("muse"), 7, muse::Variant::default()).unwrap().1.output);
    let packed = read(&muse_packed::build_artifact(&dir.path().join("packed"), 7, muse_packed::Favourites::None, true).unwrap().1.output);
    let qwen4 = |recipe: RecipeId| read(&qwen4::build_artifact(&dir.path().join(recipe.name()), 7, recipe).unwrap().1.output);
    vec![
        ("w25", common::artifact(RecipeId::W25_INT4_MXFP8).to_vec(), (2, 2)),
        ("mxfp4", common::artifact(RecipeId::MXFP4).to_vec(), (2, 2)),
        ("dense", common::dense_artifact(Variant::HF), (3, 0)),
        ("muse", muse, (5, 0)),
        ("muse-packed", packed, (5, 7)),
        ("qwen4", qwen4(RecipeId::FP8), (5, 0)),
        ("qwen4 in nvfp4", qwen4(RecipeId::NVFP4), (5, 0)),
    ]
}

/// The two-block fixture has too few layers for a valid graft.
#[test]
fn a_three_tap_drafter_needs_three_distinct_layers() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let p = Parts::of(common::artifact(recipe)).unwrap().with_three_taps(TensorFormat::Int4G32T16, [0, 0, 1]);
        assert!(matches!(open(&p), Err(ArchError::BadShape(m)) if m.contains("MtpTaps")));
    }
}

fn grafted(recipe: RecipeId) -> Vec<u8> {
    let mut params: serde_json::Value = serde_json::from_str(&sparkplug_format::fixture::params_json()).unwrap();
    params["hybrid_layer_pattern"] = json!("M-M*E");
    params["n_layers"] = json!(5);
    let base = wide::artifact(&params, recipe, 7).unwrap();
    Parts::of(&base).unwrap().with_three_taps(TensorFormat::Int4G32T16, [0, 1, 2]).seal().unwrap()
}

/// What starting on a file says, as `serve` does it: the index and the tables of the mapped file,
/// then the program its architecture id names.
fn start(path: &Path) -> Result<(u16, u8), String> {
    let store = MmapStore::open(path, ResidencyPolicy::Auto).map_err(|e| e.to_string())?;
    let arch = model_from_store(&store, &RouterConfig::default()).map_err(|e| e.to_string())?;
    Ok((arch.spec().n_blocks, arch.spec().max_k))
}

#[test]
fn every_kind_of_artifact_verifies_and_starts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.splug");
    let grafts = [("w25 with three taps", RecipeId::W25_INT4_MXFP8), ("mxfp4 with three taps", RecipeId::MXFP4)];
    for (which, bytes, spec) in converted().into_iter().chain(grafts.map(|(w, recipe)| (w, grafted(recipe), (3, 2)))) {
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(verify(&path, None).unwrap().tensors, Parts::of(&bytes).unwrap().names().len(), "{which}");
        assert_eq!(start(&path), Ok(spec), "{which}");
    }
}

/// So do artifacts as wide as the released models: the hybrid's in both recipes, and with every kind of
/// block and three taps that are layers of it.
#[test]
fn artifacts_as_wide_as_the_models_verify_and_start() {
    const GRAFT: &str = "w25 with three taps";
    let kinds = [
        ("w25", wide::nemochonk(wide::BLOCKS), RecipeId::W25_INT4_MXFP8, (2, 2)),
        ("mxfp4", wide::nemochonk(wide::BLOCKS), RecipeId::MXFP4, (2, 2)),
        (GRAFT, wide::nemochonk(wide::EVERY_BLOCK), RecipeId::W25_INT4_MXFP8, (4, 2)),
        ("qwen4", wide::qwen4(), RecipeId::FP8, (2, 0)),
        ("qwen4 in nvfp4", wide::qwen4(), RecipeId::NVFP4, (2, 0)),
        ("muse", wide::muse(), RecipeId::INT4, (2, 0)),
        ("muse-packed", wide::muse_with_drafter(), RecipeId::PACKED_INT4, (2, 7)),
    ];
    std::thread::scope(|s| {
        for (which, params, recipe, spec) in &kinds {
            s.spawn(move || {
                let mut bytes = wide::artifact(params, *recipe, 7).unwrap();
                if *which == GRAFT {
                    bytes = Parts::of(&bytes).unwrap().with_three_taps(TensorFormat::Mxfp8T16, [0, 1, 3]).seal().unwrap();
                }
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("model.splug");
                std::fs::write(&path, bytes).unwrap();
                verify(&path, None).unwrap_or_else(|e| panic!("{which}: {e}"));
                assert_eq!(start(&path), Ok(*spec), "{which}");
            });
        }
    });
}

/// The wide hybrid runs, as the model it has the id of: its router prunes. A prompt in one pass and
/// decoding, or in two and with two drafts a step, give the same tokens and the same scores. The index
/// has something to leave out: four tokens are its budget here.
#[test]
fn the_wide_hybrid_says_the_same_in_windows() {
    let mut params = wide::nemochonk(wide::BLOCKS);
    params["dsa"]["topk"] = json!(4);
    let store = Arc::new(MemStore::from_bytes(&wide::artifact(&params, RecipeId::W25_INT4_MXFP8, 7).unwrap()).unwrap());
    let said = |max_prefill_rows: u32, default_k: u8| {
        let arch = model_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
        let mut backend = ReferenceBackend::new();
        let pool_cfg = PoolConfig { slots: 1, capacity_tokens: 256, checkpoint_budget: 0, turn_keep: 0 };
        let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut backend).unwrap();
        let head = HeadConfig { screen: false, ..Default::default() };
        let cfg = EngineConfig { max_context: 256, max_prefill_rows, default_k, head, ..Default::default() };
        let e = Engine::open(cfg, EngineParts { arch, weights: store.clone(), backend: Box::new(backend), pool: Box::new(pool) }).unwrap();
        let prompt = (0..7).map(|i| 70 + (i * 37 + 11) % 300).collect();
        let ev = e.submit(GenerateRequest { logprobs: Some(8), ..GenerateRequest::greedy(prompt, 4) }).unwrap().collect_blocking();
        let scores: Vec<_> = logprobs(&ev).iter().map(|l| l.top.iter().map(|&(t, z)| (t, z.to_bits())).collect::<Vec<_>>()).collect();
        (emitted_tokens(&ev), scores)
    };
    let (decoded, windows) = std::thread::scope(|s| {
        let decoded = s.spawn(|| said(64, 0));
        (said(5, 2), decoded.join().unwrap())
    });
    assert_eq!((decoded.0.len(), decoded.1.len()), (4, 4));
    assert_eq!(decoded, windows);
}

/// The first floating-point number of a tensor: after the codes where weights share scales, unless
/// the codes are floats themselves.
fn first_float(t: &TensorDesc) -> Option<usize> {
    use TensorFormat::*;
    match t.format().unwrap() {
        RawBf16 | RawF32 | RawE4M3 | Mxfp8T16 | Fp8B128 | Q2G64Params => Some(0),
        Int4G32T16 | W25Q2 | Mxfp4 | Mxfp4S2 | PackedInt4G256 | Nvfp4 => Some(t.sub_offsets[1] as usize),
        RawU32 | Q2G64Codes => None,
    }
}

/// One thing wrong at a time, with every checksum right. A weight that is not finite, in a tensor of
/// each format in each section: `verify` names it. The first tensor of each section missing, or its
/// first matrix with the dimensions the other way round: so does starting on the file, before
/// anything runs.
#[test]
fn nothing_starts_or_verifies_with_a_tensor_wrong() {
    let names = |said: &str, t: &TensorDesc| said.contains(&t.name) || said.contains(&format!("{:?}", t.role().unwrap()));
    let wrong = |which: &str, bytes: &[u8]| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.splug");
        let good = Parts::of(bytes).unwrap();
        let mut numbers = BTreeSet::new();
        let verified = |p: &Parts| {
            std::fs::write(&path, p.seal().unwrap()).unwrap();
            match verify(&path, None) {
                Err(FormatError::Invalid(m)) => m,
                other => panic!("{which}: {other:?}"),
            }
        };
        for section in &good.sections {
            for (t, _) in &section.tensors {
                let Some(at) = first_float(t).filter(|_| numbers.insert((section.kind as u32, section.index, t.format))) else { continue };
                let mut p = good.clone();
                p.tensor(&t.name).1[at..at + 4].fill(0xFF);
                let said = verified(&p);
                assert!(said.contains(&t.name) && said.contains("finite"), "{which}, a NaN in {}: {said}", t.name);
            }
            let of = |t: &TensorDesc| t.dims().to_vec();
            let first = &section.tensors[0].0;
            let matrix = section.tensors.iter().map(|(t, _)| t).find(|t| of(t).first() != of(t).last()).expect("a matrix");
            let mut turned = good.clone();
            turned.tensor(&matrix.name).0.shape[..matrix.rank as usize].reverse();
            for (what, t, p) in [("without", first, good.clone().without(&[&first.name])), ("with a turned", matrix, turned)] {
                let said = verified(&p);
                assert!(said.contains(&t.name), "{which} {what} {}: {said}", t.name);
                let said = start(&path).unwrap_err();
                assert!(names(&said, t), "{which} {what} {}: {said}", t.name);
            }
        }
        (good.sections.len(), numbers.len())
    };
    let kinds = converted();
    let seen: Vec<_> = std::thread::scope(|s| {
        let all: Vec<_> = kinds.iter().map(|(which, bytes, _)| s.spawn(|| (*which, wrong(which, bytes)))).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    // Sections, and the formats with floating-point numbers in each.
    assert_eq!(
        seen,
        [("w25", (5, 13)), ("mxfp4", (5, 13)), ("dense", (3, 6)), ("muse", (3, 6)), ("muse-packed", (4, 8)), ("qwen4", (10, 13)), ("qwen4 in nvfp4", (10, 12))]
    );
}

/// The parts of an artifact, and what opening them says.
fn open(p: &Parts) -> Result<(u16, u8), ArchError> {
    let store = MemStore::from_bytes(&p.seal().unwrap()).unwrap();
    let arch = model_from_store(&store, &RouterConfig::default())?;
    Ok((arch.spec().n_blocks, arch.spec().max_k))
}

#[test]
fn a_model_does_not_open_without_one_of_its_tensors() {
    for (which, bytes, spec) in converted() {
        let parts = Parts::of(&bytes).unwrap();
        assert_eq!(open(&parts).unwrap(), spec, "{which}");
        for name in parts.names() {
            let d = parts.clone().tensor(&name).0.clone();
            match open(&parts.clone().without(&[&name])) {
                Err(ArchError::MissingTensor(m)) => {
                    let role = format!("{:?}", d.role().unwrap());
                    assert!(m.contains(&role) && d.layer().is_none_or(|l| m.contains(&l.to_string())), "{which} without {name}: {m}");
                }
                other => panic!("{which} opened without {name}: {other:?}"),
            }
        }
    }
}

/// The last block whole: the parameters' pattern still counts it.
#[test]
fn a_model_does_not_lose_a_block() {
    let parts = Parts::of(common::artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let last: Vec<String> = parts.names().into_iter().filter(|n| n.starts_with("blk.1.")).collect();
    let e = open(&parts.without(&last.iter().map(String::as_str).collect::<Vec<_>>())).unwrap_err();
    assert!(matches!(&e, ArchError::MissingTensor(m) if m.contains("layer Some(1)")), "{e}");
}

/// The parts a conversion may leave out stay optional, each as a whole.
#[test]
fn a_model_opens_without_its_screen_or_its_draft_head() {
    let parts = Parts::of(common::artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
    let store = |p: Parts| MemStore::from_bytes(&p.seal().unwrap()).unwrap();
    let unscreened = HybridArch::from_store(&store(parts.clone().without(&["head.q2.codes", "head.q2.params"])), Routing::unpruned()).unwrap();
    assert!(!unscreened.screen && unscreened.mtp.is_some());
    let undrafted = HybridArch::from_store(&store(parts.clone().without(&["mtp.draft_head", "mtp.shortlist_ids"])), Routing::unpruned()).unwrap();
    assert!(undrafted.screen && undrafted.mtp.is_none());
    let blocks: Vec<_> = undrafted.blocks.iter().map(|b| (b.index, b.mixer, b.ffn)).collect();
    assert_eq!(blocks, vec![(0, MixerKind::Gdp { ordinal: 0 }, FfnKind::Dense), (1, MixerKind::Dsa { kv_layer: 0 }, FfnKind::Moe)]);
}

type Change = fn(&mut TensorDesc);

/// The right tensor in another format or shape: the program would read the wrong rows.
#[test]
fn a_model_does_not_open_with_a_tensor_of_another_format_or_shape() {
    let changes: [(&str, Change); 3] = [
        ("mtp.norms", |d| d.shape = [3, 128, 0, 0]),
        ("blk.1.moe.router_biases", |d| d.format = TensorFormat::RawU32 as u16),
        ("blk.1.moe.experts", |d| d.format = TensorFormat::Mxfp4 as u16),
    ];
    for (name, change) in changes {
        let mut parts = Parts::of(common::artifact(RecipeId::W25_INT4_MXFP8)).unwrap();
        change(&mut parts.tensor(name).0);
        let role = format!("{:?}", parts.tensor(name).0.role().unwrap());
        match open(&parts) {
            Err(ArchError::BadShape(m)) => assert!(m.contains(&role), "{name}: {m}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// The descriptors a conversion would write, without the bytes: enough to open a model with.
struct Planned {
    params: Vec<u8>,
    arch: ArchId,
    recipe: RecipeId,
    tensors: Vec<TensorDesc>,
}

impl WeightStore for Planned {
    fn arch_id(&self) -> ArchId {
        self.arch
    }
    fn recipe(&self) -> RecipeId {
        self.recipe
    }
    fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
        let at = (role as u16, layer.unwrap_or(LAYER_GLOBAL));
        let desc = self.tensors.iter().find(|t| (t.role, t.layer) == at).ok_or(WeightError::Missing { role: at.0, layer })?;
        Ok(TensorView { desc, host: &[], device_addr: 0 })
    }
    fn tensors(&self) -> &[TensorDesc] {
        &self.tensors
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        (kind == MetaKind::Params).then_some(self.params.as_slice())
    }
    fn residency(&self) -> Residency {
        Residency::Device
    }
    fn total_bytes(&self) -> u64 {
        0
    }
    fn payload_region(&self) -> HostRegion {
        HostRegion { addr: 0, bytes: 0 }
    }
}

/// `required_tensors` was written for the reference model and never asked. The converter's plan for
/// it, from its `params.json` alone, has every tensor the program needs, in its format and shape —
/// so the check at open refuses no good artifact. `SPARKPLUG_NEMOCHONK_DIR` names the checkpoint's
/// directory; skipped when the file is absent.
#[test]
fn the_reference_model_s_plan_has_what_the_program_needs_if_present() {
    let path = std::env::var("SPARKPLUG_NEMOCHONK_DIR").unwrap_or_else(|_| "/path/to/nemochonk-nano".to_owned()) + "/params.json";
    let Ok(params) = std::fs::read(&path) else {
        eprintln!("skipped: {path} not present");
        return;
    };
    let dims = Dims::from_params(&params).unwrap();
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let plan = tensors(&dims, recipe, Some(44_800), None).unwrap();
        let tensors: Vec<TensorDesc> =
            plan.iter().map(|p| sparkplug_format::image::desc(&p.name, p.role as u16, p.layer, p.format as u16, &p.shape, p.bytes)).collect();
        assert_eq!(tensors.len(), 666);
        let mut store = Planned { params: params.clone(), arch: dims.arch, recipe, tensors };
        let arch = model_from_store(&store, &RouterConfig::default()).unwrap();
        assert_eq!((arch.spec().n_blocks, arch.spec().max_k), (40, 2));
        // And needs every one of them.
        assert_eq!(arch.required_tensors(recipe).len(), 666);
        store.tensors.retain(|t| t.name != "blk.36.moe.gate");
        let e = model_from_store(&store, &RouterConfig::default()).map(|_| ()).unwrap_err();
        assert!(matches!(&e, ArchError::MissingTensor(m) if m.contains("MoeGate layer Some(36)")), "{e}");
    }
}

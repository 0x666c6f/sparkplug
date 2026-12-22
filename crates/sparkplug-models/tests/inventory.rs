//! Opening an artifact that lacks a tensor (P2-13 of the W4 review). The block structure used to be
//! read off the tensors that were there, so an artifact without `blk.1.mixer_norm` was a model of
//! one block fewer, and one without `mtp.dsa.indexer.norms` a model that never speculated: other
//! tokens, no error. The structure comes from the parameters, and every tensor they call for has to
//! be there in the format and shape the program reads.
mod common;

use sparkplug_core::engine::RouterConfig;
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::RecipeId;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ArchId, WeightError};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::fixture::dense::Variant;
use sparkplug_format::fixture::muse;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::MemStore;
use sparkplug_models::{model_from_store, FfnKind, HybridArch, MixerKind, Routing};

fn muse_artifact() -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let (_, report) = muse::build_artifact(dir.path(), 7, muse::Variant::default()).unwrap();
    std::fs::read(&report.output).unwrap()
}

/// The parts of an artifact, and what opening them says.
fn open(p: &Parts) -> Result<(u16, u8), ArchError> {
    let store = MemStore::from_bytes(&p.seal().unwrap()).unwrap();
    let arch = model_from_store(&store, &RouterConfig::default())?;
    Ok((arch.spec().n_blocks, arch.spec().max_k))
}

#[test]
fn a_model_does_not_open_without_one_of_its_tensors() {
    for (which, bytes, spec) in [
        ("w25", common::artifact(RecipeId::W25_INT4_MXFP8).to_vec(), (2, 2)),
        ("mxfp4", common::artifact(RecipeId::MXFP4).to_vec(), (2, 2)),
        ("dense", common::dense_artifact(Variant::HF), (3, 0)),
        ("muse", muse_artifact(), (5, 0)),
    ] {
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
/// so the check at open refuses no good artifact. Skipped when the file is absent.
#[test]
fn the_reference_model_s_plan_has_what_the_program_needs_if_present() {
    let path = "/path/to/nemochonk-nano/params.json";
    let Ok(params) = std::fs::read(path) else {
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

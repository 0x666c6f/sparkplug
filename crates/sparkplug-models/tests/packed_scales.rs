//! MXFP4 experts rewritten when the engine starts, at seam S1: what the engine does with
//! `EngineConfig::packed_scales` and `EngineConfig::w2_columns`. The packing, the reordering and the
//! kernels that read what they leave are the device's (sparkplug-cuda `tests/packed_scales.rs` and
//! `tests/columns.rs`). Here a backend stands in for them that forgets what it has rewritten: a call that
//! reached such a tensor without saying so would fail the test, and compute NaN if it did not.
mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sparkplug_core::arch::{PackedScales, W2Columns, WindowLimits};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, RouterConfig};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{ArchId, BlockIdx, RecipeId, TokenId};
use sparkplug_core::testing::SharedBackend;
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorFormat, TensorRole, TensorView, WeightStore};
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig, WeightError};
use sparkplug_format::MemStore;
use sparkplug_models::arch_with_window;

/// An artifact whose experts are in backend memory, as residency `device` has all of it.
struct Placed {
    file: MemStore,
    experts: HashMap<Option<BlockIdx>, Dev>,
    residency: Residency,
}

impl WeightStore for Placed {
    fn arch_id(&self) -> ArchId {
        self.file.arch_id()
    }
    fn recipe(&self) -> RecipeId {
        self.file.recipe()
    }
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError> {
        let v = self.file.tensor(role, layer)?;
        Ok(match self.experts.get(&layer) {
            Some(&device_addr) if role == TensorRole::MoeExperts => TensorView { device_addr, ..v },
            _ => v,
        })
    }
    fn tensors(&self) -> &[TensorDesc] {
        self.file.tensors()
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        self.file.metadata(kind)
    }
    fn residency(&self) -> Residency {
        self.residency
    }
    fn total_bytes(&self) -> u64 {
        self.file.total_bytes()
    }
    fn payload_region(&self) -> HostRegion {
        self.file.payload_region()
    }
}

#[derive(Default)]
struct Seen {
    /// Buffers that are allocated now, and their bytes.
    live: HashMap<Dev, u64>,
    /// The tensors offered for packing, in order, and the image each was packed through.
    offered: Vec<(Dev, Dev)>,
    /// A packed tensor → a copy of it as it was.
    packed: HashMap<Dev, Dev>,
    /// The tensors offered for reordering, in order, and the image and its bytes.
    offered_w2: Vec<(Dev, Dev, u64)>,
    /// A tensor with W2 by column → a copy of it as it was, and what its calls have to say of it.
    by_column: HashMap<Dev, (Dev, u64)>,
    /// K08 calls over packed tensors, over those with W2 by column and over others.
    through_planes: u64,
    through_columns: u64,
    plain: u64,
}

impl Seen {
    /// A copy of a tensor's bytes, and `lost` of every expert overwritten.
    fn rewrite(backend: &mut SharedBackend, w: &SpkWeight, lost: std::ops::Range<u64>) -> Result<Dev, BackendError> {
        let mut all = vec![0u8; w.bytes as usize];
        backend.read(w.dev, &mut all)?;
        let copy = backend.alloc(w.bytes, MemClass::State)?;
        backend.write(copy.dev, &all)?;
        for e in 0..w.bytes / w.stride_bytes {
            backend.write(w.dev + e * w.stride_bytes + lost.start, &vec![0xFF; (lost.end - lost.start) as usize])?;
        }
        Ok(copy.dev)
    }
}

struct Packing {
    inner: SharedBackend,
    seen: Arc<Mutex<Seen>>,
    /// Finds the tensor it is offered at this place, for packing or for reordering, not usable.
    refuse: Option<usize>,
}

impl Backend for Packing {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let buf = self.inner.alloc(bytes, class)?;
        self.seen.lock().unwrap().live.insert(buf.dev, bytes);
        Ok(buf)
    }
    fn free(&mut self, buf: Buf) {
        self.seen.lock().unwrap().live.remove(&buf.dev);
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let KernelCall::Mxfp4Moe(a) = *call else { return self.inner.launch(call) };
        let mut seen = self.seen.lock().unwrap();
        let w = a.experts;
        if let Some(&(dev, aux)) = seen.by_column.get(&w.dev) {
            assert_eq!(w.aux, aux, "a call over reordered experts says what they are now");
            seen.through_columns += 1;
            return self.inner.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: SpkWeight { dev, aux: 0, ..w }, ..*a }));
        }
        let Some(&dev) = seen.packed.get(&w.dev) else {
            assert_eq!(w.aux, 0, "planes nobody made");
            seen.plain += 1;
            return self.inner.launch(call);
        };
        assert_eq!(w.aux, w.dev + w.sub_offsets[1], "a call over packed experts names their planes");
        seen.through_planes += 1;
        self.inner.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: SpkWeight { dev, aux: 0, ..w }, ..*a }))
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn s2_pack(&mut self, w: &SpkWeight, image: Dev, install: bool) -> Result<Option<SpkS2Stats>, BackendError> {
        let mut seen = self.seen.lock().unwrap();
        let (experts, plane) = (w.bytes / w.stride_bytes, w.sub_offsets[2] - w.sub_offsets[1]);
        assert!(install && w.format == TensorFormat::Mxfp4 as u32 && w.aux == 0, "{w:?}");
        assert!(seen.live.get(&image).is_some_and(|&b| b >= experts * plane), "no room for {experts} planes of {plane} bytes");
        let usable = self.refuse != Some(seen.offered.len());
        seen.offered.push((w.dev, image));
        if usable {
            let copy = Seen::rewrite(&mut self.inner, w, w.sub_offsets[1]..w.sub_offsets[2])?;
            seen.packed.insert(w.dev, copy);
        }
        let n = seen.offered.len() as u32;
        Ok(Some(SpkS2Stats { experts: experts as u32, w1_far: 10 * n, w2_far: n, most_w1_far: 7 - n, changed: 0, usable: usable as u32 }))
    }
    fn w2_columns(&mut self, w: &SpkWeight, image: Dev, image_bytes: u64) -> Result<Option<SpkColumnsStats>, BackendError> {
        let mut seen = self.seen.lock().unwrap();
        assert!(w.format == TensorFormat::Mxfp4 as u32 && w.aux == 0, "{w:?}");
        assert!(seen.live.get(&image).is_some_and(|&b| b >= image_bytes) && image_bytes >= w.stride_bytes - w.sub_offsets[2], "no room for W2 of an expert");
        let usable = self.refuse != Some(seen.offered_w2.len());
        seen.offered_w2.push((w.dev, image, image_bytes));
        let n = seen.offered_w2.len() as u32;
        // Every second tensor has crowded tiles.
        let aux = if usable { [SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED][n as usize % 2] } else { 0 };
        if usable {
            let copy = Seen::rewrite(&mut self.inner, w, w.sub_offsets[2]..w.stride_bytes)?;
            seen.by_column.insert(w.dev, (copy, aux));
        }
        Ok(Some(SpkColumnsStats { experts: (w.bytes / w.stride_bytes) as u32, far_rows: 10 * n, crowded: n, aux: aux as u32 }))
    }
}

struct Opened {
    engine: Engine,
    seen: Arc<Mutex<Seen>>,
    /// The artifact's tensors of MXFP4 experts.
    tensors: u32,
}

fn open(recipe: RecipeId, residency: Residency, (packed_scales, w2_columns): (bool, bool), refuse: Option<usize>) -> Opened {
    let file = MemStore::from_bytes(common::artifact(recipe)).unwrap();
    let mut shared = SharedBackend::new();
    let mut experts = HashMap::new();
    if residency == Residency::Device {
        shared.adopt(file.payload_region(), true).unwrap();
        for t in file.tensors().iter().filter(|t| t.role() == Some(TensorRole::MoeExperts)) {
            let buf = shared.alloc(t.bytes, MemClass::State).unwrap();
            shared.write(buf.dev, file.tensor(TensorRole::MoeExperts, t.layer()).unwrap().host).unwrap();
            experts.insert(t.layer(), buf.dev);
        }
    }
    let tensors = file.tensors().iter().filter(|t| t.role() == Some(TensorRole::MoeExperts) && t.format() == Some(TensorFormat::Mxfp4)).count() as u32;
    let store = Arc::new(Placed { file, experts, residency });
    let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::V1).unwrap();
    let pool_cfg = PoolConfig { slots: 1, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool_cfg, &mut shared).unwrap();
    let seen = Arc::<Mutex<Seen>>::default();
    let backend = Box::new(Packing { inner: shared, seen: seen.clone(), refuse });
    let head = HeadConfig { screen: false, ..Default::default() };
    let cfg = EngineConfig { max_context: 1024, default_k: 2, head, packed_scales, w2_columns, ..Default::default() };
    let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }).unwrap();
    Opened { engine, seen, tensors }
}

fn tokens(o: &Opened, prompt: &[TokenId]) -> Vec<TokenId> {
    emitted_tokens(&o.engine.submit(GenerateRequest::greedy(prompt.to_vec(), 30)).unwrap().collect_blocking())
}

/// The trunk's experts (recipe `mxfp4`) and the drafter's (both recipes) are each offered once, through
/// one image that is freed again; every later call over a packed tensor names its planes, one over
/// a tensor that was not usable names none, and the tokens are those of an engine that packs nothing.
#[test]
fn packed_experts_are_called_through_their_planes_and_no_token_changes() {
    let prompt = common::long_prompt(&common::rig(), 70);
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let off = open(recipe, Residency::Device, (false, false), None);
        let want = tokens(&off, &prompt);
        assert!(want.len() >= 10 && off.tensors > 0);
        assert!(off.seen.lock().unwrap().offered.is_empty(), "nothing is packed unless it is asked for");
        assert_eq!(off.engine.stats().packed_scales, PackedScales::default());

        for refuse in [None, Some(0)] {
            let on = open(recipe, Residency::Device, (true, false), refuse);
            assert_eq!(tokens(&on, &prompt), want, "recipe {recipe:?}, refused {refuse:?}");
            let seen = on.seen.lock().unwrap();
            let n = on.tensors;
            assert_eq!(seen.offered.len() as u32, n, "every MXFP4 tensor once");
            assert!(seen.offered.iter().all(|o| o.1 == seen.offered[0].1 && !seen.live.contains_key(&o.1)), "one image, freed again");
            assert_eq!(seen.through_planes > 0, n > refuse.is_some() as u32);
            assert_eq!(seen.plain > 0, refuse.is_some());
            let s = on.engine.stats().packed_scales;
            assert_eq!((s.tensors, s.packed), (n, n - refuse.is_some() as u32));
            assert_eq!((s.w1_far, s.w2_far, s.most_w1_far), (10 * (1..=n as u64).sum::<u64>(), (1..=n as u64).sum(), 6));
            assert!(s.experts > 0);
        }
    }
}

/// Only the engine's own copies are written: a mapped artifact is left alone, whatever the switch says.
#[test]
fn a_mapped_artifact_is_never_rewritten() {
    let o = open(RecipeId::MXFP4, Residency::HostOnly, (true, true), None);
    assert!(tokens(&o, &common::long_prompt(&common::rig(), 30)).len() >= 10);
    let seen = o.seen.lock().unwrap();
    assert!(seen.offered.is_empty() && seen.offered_w2.is_empty());
    let s = o.engine.stats();
    assert_eq!((s.packed_scales, s.w2_columns), (PackedScales::default(), W2Columns::default()));
}

/// Recipe `mxfp4`: the trunk's experts and the drafter's are each offered once for W2 by column, unless their
/// scales are packed, through one image that is freed again; every later call says what it is over, and the
/// tokens are those of an engine that leaves W2 by row. Recipe `w25`, whose drafter has MXFP4 experts too, is
/// left alone.
#[test]
fn w2_is_reordered_in_recipe_mxfp4_alone_and_no_token_changes() {
    assert!(EngineConfig::default().w2_columns, "on unless it is turned off");
    let prompt = common::long_prompt(&common::rig(), 70);
    let w25 = open(RecipeId::W25_INT4_MXFP8, Residency::Device, (false, true), None);
    assert!(tokens(&w25, &prompt).len() >= 10);
    let seen = w25.seen.lock().unwrap();
    assert!(w25.tensors > 0 && seen.plain > 0 && seen.offered_w2.is_empty());
    assert_eq!(w25.engine.stats().w2_columns, W2Columns::default());

    let want = tokens(&open(RecipeId::MXFP4, Residency::Device, (false, false), None), &prompt);
    for refuse in [None, Some(0)] {
        let on = open(RecipeId::MXFP4, Residency::Device, (false, true), refuse);
        assert_eq!(tokens(&on, &prompt), want, "refused {refuse:?}");
        let (seen, n) = (on.seen.lock().unwrap(), on.tensors);
        assert!(n > 1 && seen.offered_w2.len() as u32 == n, "every MXFP4 tensor once");
        assert!(
            seen.offered_w2.iter().all(|o| (o.1, o.2) == (seen.offered_w2[0].1, seen.offered_w2[0].2) && !seen.live.contains_key(&o.1)),
            "one image, freed again"
        );
        assert!(seen.through_columns > 0 && (seen.plain > 0) == refuse.is_some());
        let s = on.engine.stats().w2_columns;
        assert_eq!((s.tensors, s.stored), (n, n - refuse.is_some() as u32));
        assert_eq!((s.far_rows, s.crowded), (10 * (1..=n as u64).sum::<u64>(), (1..=n as u64).sum::<u64>()));
        assert!(s.experts > 0);
    }

    // Packed scales come first: what they have taken is not offered.
    let both = open(RecipeId::MXFP4, Residency::Device, (true, true), Some(0));
    assert_eq!(tokens(&both, &prompt), want);
    let seen = both.seen.lock().unwrap();
    assert!(seen.offered.len() as u32 == both.tensors && seen.offered_w2.len() == 1 && seen.offered_w2[0].0 == seen.offered[0].0);
    assert!(seen.through_planes > 0 && seen.plain > 0);
}

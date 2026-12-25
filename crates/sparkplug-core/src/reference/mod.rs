//! `ReferenceBackend`: the 14 kernel families in scalar FP32 — the oracle every CUDA kernel is
//! tested against (seam S2) — and the dense GQA families K15 and K16, which only it has. Calls
//! execute immediately; `begin_graph`/`end_graph`/`run_graph` record and replay the call list, so
//! graph-shaped control flow is testable without a GPU.
mod common;
pub mod fp8;
mod guard;
mod k01;
mod k02;
mod k03;
mod k05;
mod k06;
pub mod k09;
mod k11;
mod k12;
pub mod k13;
mod k14;
pub mod k15;
mod k16;
pub mod mem;
pub mod paged;
mod tree;
pub mod v3;
pub mod vision;
pub mod vision_preprocess;

use std::collections::BTreeMap;

use crate::backend::*;
use crate::backend_v3::{OwnedV3, V3Call, V3Op};
use crate::error::BackendError;
use crate::picture::{PictureInput, PictureSpec};
use crate::tree::TreeCall;
use crate::weights::HostRegion;
pub use mem::Mem;
use vision::{VisionEncoderConfig, VisionEncoderWeights, VisionImageInput};

/// A recorded operation of a reference "graph".
#[derive(Debug, Clone)]
enum Op {
    Call(Box<OwnedCall>),
    Dense(Box<OwnedDense>),
    Tree(Box<tree::OwnedTree>),
    V3(Box<OwnedV3>),
    Copy(BufSlice, BufSlice),
}

#[derive(Debug, Clone)]
enum OwnedDense {
    GqaKv(SpkGqaKvArgs),
    GqaAttend(SpkGqaAttendArgs),
}

impl OwnedDense {
    fn from(c: &DenseCall<'_>) -> OwnedDense {
        match *c {
            DenseCall::GqaKv(a) => OwnedDense::GqaKv(*a),
            DenseCall::GqaAttend(a) => OwnedDense::GqaAttend(*a),
        }
    }
    fn as_call(&self) -> DenseCall<'_> {
        match self {
            OwnedDense::GqaKv(a) => DenseCall::GqaKv(a),
            OwnedDense::GqaAttend(a) => DenseCall::GqaAttend(a),
        }
    }
}

/// The CPU oracle.
pub struct ReferenceBackend {
    mem: Mem,
    caps: DeviceCaps,
    recording: Option<Vec<Op>>,
    graphs: Vec<Vec<Op>>,
    launches: BTreeMap<&'static str, u64>,
    encoder: Option<Box<Encoder>>,
}

/// The image encoder of [`ReferenceBackend::open_pictures`].
struct Encoder {
    cfg: VisionEncoderConfig,
    weights: VisionEncoderWeights,
    spec: PictureSpec,
    /// Where the rows of a picture go.
    out: Dev,
    /// The picture under way, and the calls of [`Backend::encode_more`] it still takes: one for each layer.
    under_way: Option<(VisionImageInput, usize)>,
}

impl Default for ReferenceBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ReferenceBackend {
    pub fn new() -> Self {
        ReferenceBackend {
            mem: Mem::default(),
            caps: DeviceCaps {
                name: "reference (CPU FP32)".into(),
                is_reference: true,
                sm_count: 0,
                in_graph_stochastic: true,
                mtp_drafter: true,
                head_screen: true,
                step_entries: SPK_MAX_BATCH,
            },
            recording: None,
            graphs: vec![],
            launches: BTreeMap::new(),
            encoder: None,
        }
    }

    /// Opens an image encoder for pictures of up to `max_patches` patches.
    pub fn open_pictures(&mut self, cfg: VisionEncoderConfig, weights: VisionEncoderWeights, max_patches: usize) -> Result<(), BackendError> {
        weights.validate(&cfg).map_err(BackendError::Invalid)?;
        let spec = PictureSpec::of(&cfg, max_patches);
        let out = self.mem.alloc(spec.max_tokens as u64 * spec.width as u64 * 4);
        self.encoder = Some(Box::new(Encoder { cfg, weights, spec, out, under_way: None }));
        Ok(())
    }

    /// Direct access to memory, for tests and verification.
    pub fn mem(&self) -> &Mem {
        &self.mem
    }
    pub fn mem_mut(&mut self) -> &mut Mem {
        &mut self.mem
    }

    /// What graph `g` recorded: its launches in order, each with all its arguments.
    pub fn recorded(&self, g: GraphId) -> Option<Vec<String>> {
        Some(self.graphs.get(g.0 as usize)?.iter().map(|op| format!("{op:?}")).collect())
    }

    /// Launch counts since creation, per kernel family; those of `backend_v3` per operation.
    pub fn launch_counts(&self) -> &BTreeMap<&'static str, u64> {
        &self.launches
    }

    fn execute(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.family()).or_default() += 1;
        // A batched call is, by definition, the calls of its entries. A kernel that would reach the
        // state of another slot is refused (`guard`).
        match call.split_entries()? {
            Some(entries) => guard::entries(&mut self.mem, &entries, Self::run),
            None => guard::call(&mut self.mem, call, Self::run),
        }
    }

    fn run(m: &mut Mem, call: &KernelCall<'_>) -> Result<(), BackendError> {
        match *call {
            KernelCall::EmbedGather(a) => k01::embed_gather(m, a),
            KernelCall::ResidNorm(a) => k02::resid_norm(m, a),
            KernelCall::LinearPrefill(a) if a.takes_fp8() => k03::linear_fp8(m, a),
            KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) => k03::linear(m, a),
            KernelCall::RouterTopk(a) => k05::router_topk(m, a),
            // Only K07 has a ring; the other two write a slot of `h` for every route.
            KernelCall::W25Decode(a) | KernelCall::Mxfp4Moe(a) if !a.h_has_every_slot() => {
                common::invalid(format!("{}: h has room for {} of {} rows", call.family(), a.chunk_rows, a.rows))
            }
            KernelCall::W25Decode(a) | KernelCall::W25Prefill(a) => k06::experts(m, a, k06::Kind::W25),
            KernelCall::Mxfp4Moe(a) => k06::experts(m, a, k06::Kind::Mxfp4),
            KernelCall::GdpDecode(a) => k09::gdp_decode(m, a),
            KernelCall::GdpPrefill(a) => k09::gdp_prefill(m, a),
            KernelCall::DsaIndex(a) => k11::dsa_index(m, a),
            KernelCall::SmqaAttend(a) => k12::smqa_attend(m, a),
            KernelCall::HeadScreen(a) => k13::head(m, a),
            KernelCall::SampleVerify(a) => k14::sample_verify(m, a),
        }
    }

    fn execute_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.family()).or_default() += 1;
        // A prefill pass brings its own position and has no control block.
        let of_step = |ctl: Dev, from_ctl: u32| if from_ctl != 0 { ctl } else { 0 };
        let m = &mut self.mem;
        match *call {
            DenseCall::GqaKv(a) => guard::one_slot(m, call.family(), of_step(a.ctl, a.from_ctl), a.slot, |m| k15::gqa_kv(m, a)),
            DenseCall::GqaAttend(a) => guard::one_slot(m, call.family(), of_step(a.ctl, a.from_ctl), a.slot, |m| k16::gqa_attend(m, a)),
        }
    }

    fn execute_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.family()).or_default() += 1;
        let (ctl, record) = match *call {
            TreeCall::GdpDecode(a, _) => (a.ctl, a.slot),
            TreeCall::DsaIndex(a, _) => (a.ctl, a.slot),
            TreeCall::SampleVerify(..) => (0, 0),
            TreeCall::KvCommit(a) => (a.ctl, a.slot),
        };
        guard::one_slot(&mut self.mem, call.family(), ctl, record, |m| tree::execute(m, call))
    }

    fn execute_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.op().name()).or_default() += 1;
        v3::run(&mut self.mem, call)
    }
}

impl Backend for ReferenceBackend {
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let dev = self.mem.alloc(bytes);
        if class == MemClass::State {
            self.mem.hold_state(dev);
        }
        Ok(Buf { dev, bytes, class })
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.mem.name_pages(arrays.iter().map(|a| a.dev), names);
    }
    fn free(&mut self, buf: Buf) {
        self.mem.free(buf.dev);
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.mem.adopt(region.addr, region.bytes, !read_only);
        Ok(region.addr)
    }
    /// Every row is computed on its own, whatever the launch holds.
    fn max_window_rows(&self) -> u32 {
        crate::arch::WindowLimits::MAX_ROWS
    }
    /// The path's arithmetic needs no scratch here (`k03::linear_fp8`).
    fn prefill_fp8(&mut self, _scratch: Dev, _bytes: u64) -> Result<bool, BackendError> {
        Ok(true)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        if dst.bytes != src.bytes {
            return Err(BackendError::Invalid("copy size mismatch".into()));
        }
        if let Some(rec) = &mut self.recording {
            rec.push(Op::Copy(dst, src));
            return Ok(());
        }
        self.mem.copy(dst.dev, src.dev, src.bytes)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let Some(rec) = &mut self.recording {
            rec.push(Op::Call(Box::new(OwnedCall::of(call))));
            return Ok(());
        }
        self.execute(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("capture already in progress".into()));
        }
        self.recording = Some(vec![]);
        Ok(())
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        let ops = self.recording.take().ok_or_else(|| BackendError::Capture("no capture in progress".into()))?;
        self.graphs.push(ops);
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }
    fn abort_graph(&mut self) {
        self.recording = None;
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let ops = self.graphs.get(g.0 as usize).cloned().ok_or_else(|| BackendError::Invalid(format!("no graph {g:?}")))?;
        for op in &ops {
            match op {
                Op::Call(c) => self.execute(&c.as_call())?,
                Op::Dense(c) => self.execute_dense(&c.as_call())?,
                Op::Tree(c) => self.execute_tree(&c.as_call())?,
                Op::V3(c) => self.execute_v3(&c.as_call())?,
                Op::Copy(d, s) => self.mem.copy(d.dev, s.dev, s.bytes)?,
            }
        }
        Ok(())
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    fn pictures(&self) -> Option<PictureSpec> {
        self.encoder.as_ref().map(|e| e.spec)
    }
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        let Some(e) = &mut self.encoder else { return Err(BackendError::Unsupported("no image encoder".into())) };
        e.spec.grid(picture).map_err(BackendError::Invalid)?;
        let image = VisionImageInput { height: picture.height() as usize, width: picture.width() as usize, chw: picture.chw().to_vec() };
        e.under_way = Some((image, e.cfg.num_hidden_layers));
        Ok(())
    }
    /// All of the pass runs in its last call.
    fn encode_more(&mut self, _rows: u32) -> Result<Option<Dev>, BackendError> {
        let Some((e, (image, calls))) = self.encoder.as_mut().and_then(|e| e.under_way.take().map(|picture| (e, picture))) else {
            return Err(BackendError::Invalid("no picture is under way".into()));
        };
        if calls > 1 {
            e.under_way = Some((image, calls - 1));
            return Ok(None);
        }
        let rows = vision::encode_images(&e.cfg, &e.weights, &[image]).map_err(BackendError::Invalid)?;
        self.mem.write(e.out, &crate::numerics::f32_bytes(&rows))?;
        Ok(Some(e.out))
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("host writes cannot be captured".into()));
        }
        self.mem.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.mem.read_into(src, out)
    }
    fn has_dense_kernels(&self) -> bool {
        true
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        if let Some(rec) = &mut self.recording {
            rec.push(Op::Dense(Box::new(OwnedDense::from(call))));
            return Ok(());
        }
        self.execute_dense(call)
    }
    /// As many as its entries can have.
    fn max_program_rows(&self) -> u32 {
        SPK_MAX_BATCH * crate::arch::WindowLimits::MAX_ROWS
    }
    fn has_tree_kernels(&self) -> bool {
        true
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        if let Some(rec) = &mut self.recording {
            rec.push(Op::Tree(Box::new(tree::OwnedTree::from(call))));
            return Ok(());
        }
        self.execute_tree(call)
    }
    fn supports_v3(&self, _op: V3Op) -> bool {
        true
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        if let Some(rec) = &mut self.recording {
            rec.push(Op::V3(Box::new(call.into())));
            return Ok(());
        }
        self.execute_v3(call)
    }
}

#[cfg(test)]
mod batched;
#[cfg(test)]
mod tests;

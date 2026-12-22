//! `ReferenceBackend`: the 14 kernel families in scalar FP32 — the oracle every CUDA kernel is
//! tested against (seam S2) — and the dense GQA families K15 and K16, which only it has. Calls
//! execute immediately; `begin_graph`/`end_graph`/`run_graph` record and replay the call list, so
//! graph-shaped control flow is testable without a GPU.
mod common;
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
mod tree;

use std::collections::BTreeMap;

use crate::backend::*;
use crate::error::BackendError;
use crate::tree::TreeCall;
use crate::weights::HostRegion;
pub use mem::Mem;

/// A recorded operation of a reference "graph".
#[derive(Debug, Clone)]
enum Op {
    Call(Box<OwnedCall>),
    Dense(Box<OwnedDense>),
    Tree(Box<tree::OwnedTree>),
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

#[derive(Debug, Clone)]
enum OwnedCall {
    EmbedGather(SpkEmbedGatherArgs),
    ResidNorm(SpkResidNormArgs),
    LinearDecode(SpkLinearArgs),
    LinearPrefill(SpkLinearArgs),
    RouterTopk(SpkRouterArgs),
    W25Decode(SpkExpertArgs),
    W25Prefill(SpkExpertArgs),
    Mxfp4Moe(SpkExpertArgs),
    GdpDecode(SpkGdpDecodeArgs),
    GdpPrefill(SpkGdpPrefillArgs),
    DsaIndex(SpkDsaIndexArgs),
    SmqaAttend(SpkSmqaArgs),
    HeadScreen(SpkHeadArgs),
    SampleVerify(SpkSampleArgs),
}

impl OwnedCall {
    fn from(c: &KernelCall<'_>) -> OwnedCall {
        match *c {
            KernelCall::EmbedGather(a) => OwnedCall::EmbedGather(*a),
            KernelCall::ResidNorm(a) => OwnedCall::ResidNorm(*a),
            KernelCall::LinearDecode(a) => OwnedCall::LinearDecode(*a),
            KernelCall::LinearPrefill(a) => OwnedCall::LinearPrefill(*a),
            KernelCall::RouterTopk(a) => OwnedCall::RouterTopk(*a),
            KernelCall::W25Decode(a) => OwnedCall::W25Decode(*a),
            KernelCall::W25Prefill(a) => OwnedCall::W25Prefill(*a),
            KernelCall::Mxfp4Moe(a) => OwnedCall::Mxfp4Moe(*a),
            KernelCall::GdpDecode(a) => OwnedCall::GdpDecode(*a),
            KernelCall::GdpPrefill(a) => OwnedCall::GdpPrefill(*a),
            KernelCall::DsaIndex(a) => OwnedCall::DsaIndex(*a),
            KernelCall::SmqaAttend(a) => OwnedCall::SmqaAttend(*a),
            KernelCall::HeadScreen(a) => OwnedCall::HeadScreen(*a),
            KernelCall::SampleVerify(a) => OwnedCall::SampleVerify(*a),
        }
    }
    fn as_call(&self) -> KernelCall<'_> {
        match self {
            OwnedCall::EmbedGather(a) => KernelCall::EmbedGather(a),
            OwnedCall::ResidNorm(a) => KernelCall::ResidNorm(a),
            OwnedCall::LinearDecode(a) => KernelCall::LinearDecode(a),
            OwnedCall::LinearPrefill(a) => KernelCall::LinearPrefill(a),
            OwnedCall::RouterTopk(a) => KernelCall::RouterTopk(a),
            OwnedCall::W25Decode(a) => KernelCall::W25Decode(a),
            OwnedCall::W25Prefill(a) => KernelCall::W25Prefill(a),
            OwnedCall::Mxfp4Moe(a) => KernelCall::Mxfp4Moe(a),
            OwnedCall::GdpDecode(a) => KernelCall::GdpDecode(a),
            OwnedCall::GdpPrefill(a) => KernelCall::GdpPrefill(a),
            OwnedCall::DsaIndex(a) => KernelCall::DsaIndex(a),
            OwnedCall::SmqaAttend(a) => KernelCall::SmqaAttend(a),
            OwnedCall::HeadScreen(a) => KernelCall::HeadScreen(a),
            OwnedCall::SampleVerify(a) => KernelCall::SampleVerify(a),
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
            },
            recording: None,
            graphs: vec![],
            launches: BTreeMap::new(),
        }
    }

    /// Direct access to memory, for tests and verification.
    pub fn mem(&self) -> &Mem {
        &self.mem
    }
    pub fn mem_mut(&mut self) -> &mut Mem {
        &mut self.mem
    }

    /// Launch counts per kernel family since creation.
    pub fn launch_counts(&self) -> &BTreeMap<&'static str, u64> {
        &self.launches
    }

    fn execute(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.family()).or_default() += 1;
        let m = &mut self.mem;
        match *call {
            KernelCall::EmbedGather(a) => k01::embed_gather(m, a),
            KernelCall::ResidNorm(a) => k02::resid_norm(m, a),
            KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) => k03::linear(m, a),
            KernelCall::RouterTopk(a) => k05::router_topk(m, a),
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
        match *call {
            DenseCall::GqaKv(a) => k15::gqa_kv(&mut self.mem, a),
            DenseCall::GqaAttend(a) => k16::gqa_attend(&mut self.mem, a),
        }
    }

    fn execute_tree(&mut self, call: &TreeCall<'_>) -> Result<(), BackendError> {
        *self.launches.entry(call.family()).or_default() += 1;
        tree::execute(&mut self.mem, call)
    }
}

impl Backend for ReferenceBackend {
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&mut self, bytes: u64, _class: MemClass) -> Result<Buf, BackendError> {
        let class = _class;
        Ok(Buf { dev: self.mem.alloc(bytes), bytes, class })
    }
    fn free(&mut self, buf: Buf) {
        self.mem.free(buf.dev);
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.mem.adopt(region.addr, region.bytes, !read_only);
        Ok(region.addr)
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
            rec.push(Op::Call(Box::new(OwnedCall::from(call))));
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
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let ops = self.graphs.get(g.0 as usize).cloned().ok_or_else(|| BackendError::Invalid(format!("no graph {g:?}")))?;
        for op in &ops {
            match op {
                Op::Call(c) => self.execute(&c.as_call())?,
                Op::Dense(c) => self.execute_dense(&c.as_call())?,
                Op::Tree(c) => self.execute_tree(&c.as_call())?,
                Op::Copy(d, s) => self.mem.copy(d.dev, s.dev, s.bytes)?,
            }
        }
        Ok(())
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        Ok(())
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
    /// Every row is computed on its own, whatever the launch holds: a window is as long as the
    /// step control block allows.
    fn max_window_rows(&self) -> u32 {
        crate::arch::WindowLimits::MAX_ROWS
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
}

#[cfg(test)]
mod tests;

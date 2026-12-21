//! `ReferenceBackend`: the 14 kernel families in scalar FP32 — the oracle every CUDA kernel is
//! tested against (seam S2). Calls execute immediately; `begin_graph`/`end_graph`/`run_graph`
//! record and replay the call list, so graph-shaped control flow is testable without a GPU.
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
pub mod mem;

use std::collections::BTreeMap;

use crate::backend::*;
use crate::error::BackendError;
use crate::weights::HostRegion;
pub use mem::Mem;

/// A recorded operation of a reference "graph".
#[derive(Debug, Clone)]
enum Op {
    Call(Box<OwnedCall>),
    Copy(BufSlice, BufSlice),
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
                step_entries: SPK_MAX_ENTRIES,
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
        // A batched call is, by definition, the calls of its entries.
        if let Some(entries) = call.split_entries() {
            check_entries(call)?;
            return entries.iter().try_for_each(|c| Self::run(&mut self.mem, &c.as_call()));
        }
        Self::run(&mut self.mem, call)
    }

    fn run(m: &mut Mem, call: &KernelCall<'_>) -> Result<(), BackendError> {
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
}

/// Whether the rows of a batched per-entry call are whole entries.
fn check_entries(call: &KernelCall<'_>) -> Result<u32, BackendError> {
    match *call {
        KernelCall::GdpDecode(a) => entry_count(a.rows, a.entry_rows),
        KernelCall::DsaIndex(a) => entry_count(a.rows, a.entry_rows),
        KernelCall::SmqaAttend(a) => entry_count(a.rows, a.entry_rows),
        KernelCall::HeadScreen(a) => entry_count(a.rows, a.entry_rows),
        KernelCall::SampleVerify(a) => entry_count(a.rows, a.entry_rows),
        _ => Ok(1),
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
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let ops = self.graphs.get(g.0 as usize).cloned().ok_or_else(|| BackendError::Invalid(format!("no graph {g:?}")))?;
        for op in &ops {
            match op {
                Op::Call(c) => self.execute(&c.as_call())?,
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
        let v = self.mem.read(src, out.len())?;
        out.copy_from_slice(&v);
        Ok(())
    }
}

#[cfg(test)]
mod tests;

//! `RefM2`: the CPU oracle of the M2 entry points, on top of `sparkplug-core`'s
//! `ReferenceBackend`.
//!
//! It executes the 14 families with the core oracle and the M2 calls with the functions of
//! [`super::glue`] and [`crate::levers`], on the same memory. Like the core oracle it records and
//! replays launch lists, so everything about graphs — capture, replay, padding, eager fallback —
//! is testable without a device; unlike it, a list here can hold M2 calls and can be inspected.
use std::collections::BTreeMap;

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::{Mem, ReferenceBackend};
use sparkplug_core::weights::HostRegion;

use super::glue;
use super::launch::{Launch, M2Backend, M2Call, OwnedCall};
use crate::levers::{l1_draft_screen, l2_sparse_w2, l3_factor_commit, l4_fusion};

pub struct RefM2 {
    inner: ReferenceBackend,
    recording: Option<Vec<Launch>>,
    graphs: Vec<Vec<Launch>>,
    m2_launches: BTreeMap<&'static str, u64>,
    executed: u64,
}

impl Default for RefM2 {
    fn default() -> Self {
        Self::new()
    }
}

impl RefM2 {
    pub fn new() -> RefM2 {
        RefM2 { inner: ReferenceBackend::new(), recording: None, graphs: vec![], m2_launches: BTreeMap::new(), executed: 0 }
    }

    /// Direct access to memory, for tests and verification.
    pub fn mem(&self) -> &Mem {
        self.inner.mem()
    }
    pub fn mem_mut(&mut self) -> &mut Mem {
        self.inner.mem_mut()
    }

    /// The launch list of a captured graph.
    pub fn graph(&self, g: GraphId) -> Option<&[Launch]> {
        self.graphs.get(g.0 as usize).map(Vec::as_slice)
    }

    /// Executed launches per kernel family (the fused calls of L4 count under the families they
    /// expand to).
    pub fn family_counts(&self) -> &BTreeMap<&'static str, u64> {
        self.inner.launch_counts()
    }

    /// Executed M2 calls per C function.
    pub fn m2_counts(&self) -> &BTreeMap<&'static str, u64> {
        &self.m2_launches
    }

    /// Launches executed since creation: one per element of a launch list, whatever it expands to.
    pub fn executed(&self) -> u64 {
        self.executed
    }

    fn execute(&mut self, launch: &Launch) -> Result<(), BackendError> {
        self.executed += 1;
        match launch {
            Launch::Kernel(c) => self.inner.launch(&c.as_call()),
            Launch::Copy(d, s) => self.inner.copy(*d, *s),
            Launch::M2(c) => self.execute_m2(c),
        }
    }

    fn execute_m2(&mut self, call: &M2Call) -> Result<(), BackendError> {
        *self.m2_launches.entry(call.name()).or_default() += 1;
        if let Some(run) = l4_fusion::expand(call) {
            return run.iter().try_for_each(|c: &OwnedCall| self.inner.launch(&c.as_call()));
        }
        let m = self.inner.mem_mut();
        match call {
            M2Call::SgBegin(a) => glue::sg_begin(m, a),
            M2Call::SgEnd(a) => glue::sg_end(m, a),
            M2Call::DraftHeadScreen(a) => l1_draft_screen::screen(m, a),
            M2Call::SparseW2(a) => l2_sparse_w2::sparse_w2(m, a),
            M2Call::GdpDecodeFactor(a) => l3_factor_commit::decode_factor(m, a),
            M2Call::GdpMaterialize(a) => l3_factor_commit::materialize(m, a),
            M2Call::RouterLatent(..) | M2Call::DsaSelect(..) | M2Call::ExpertsLatentUp(..) => unreachable!("fused calls expand"),
        }
    }

    fn enqueue(&mut self, launch: Launch) -> Result<(), BackendError> {
        match &mut self.recording {
            Some(list) => {
                list.push(launch);
                Ok(())
            }
            None => self.execute(&launch),
        }
    }
}

impl M2Backend for RefM2 {
    fn launch_m2(&mut self, call: &M2Call) -> Result<(), BackendError> {
        self.enqueue(Launch::M2(*call))
    }
    fn as_backend(&mut self) -> &mut dyn Backend {
        self
    }
}

impl Backend for RefM2 {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("allocations cannot be captured".into()));
        }
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        if dst.bytes != src.bytes {
            return Err(BackendError::Invalid("copy size mismatch".into()));
        }
        self.enqueue(Launch::Copy(dst, src))
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.enqueue(Launch::Kernel(OwnedCall::of(call)))
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("capture already in progress".into()));
        }
        self.recording = Some(vec![]);
        Ok(())
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        let list = self.recording.take().ok_or_else(|| BackendError::Capture("no capture in progress".into()))?;
        self.graphs.push(list);
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("a graph cannot be launched inside a capture".into()));
        }
        let list = self.graphs.get(g.0 as usize).cloned().ok_or_else(|| BackendError::Invalid(format!("no graph {g:?}")))?;
        list.iter().try_for_each(|l| self.execute(l))
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        // As on the device: a stream cannot be synchronised while it is being captured.
        if self.recording.is_some() {
            return Err(BackendError::Capture("a sync cannot be captured".into()));
        }
        Ok(())
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("host writes cannot be captured".into()));
        }
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        if self.recording.is_some() {
            return Err(BackendError::Capture("host reads cannot be captured".into()));
        }
        self.inner.read(src, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step_graph::glue::{SpkSgArgs, SPK_SG_ADVANCE};

    #[test]
    fn a_captured_list_replays_kernel_calls_copies_and_m2_calls_in_order() {
        let mut be = RefM2::new();
        let ctl = be.alloc(512, MemClass::Control).unwrap();
        let (a, b) = (be.alloc(8, MemClass::Scratch).unwrap(), be.alloc(8, MemClass::Scratch).unwrap());
        let mut c = SpkStepCtl { k_drafts: 0, rows: 1, ..Default::default() };
        c.next_drafts = [41, glue::SPK_NO_DRAFT, 0, 0, 0, 0, 0, 0];
        be.write(ctl.dev, &c.to_bytes()).unwrap();
        be.write(a.dev, &7u64.to_le_bytes()).unwrap();

        be.begin_graph().unwrap();
        be.copy(b.all(), a.all()).unwrap();
        let end = SpkSgArgs { ctls: ctl.dev, entries: 1, k: 2, flags: SPK_SG_ADVANCE, ..Default::default() };
        be.launch_m2(&M2Call::SgEnd(end)).unwrap();
        // Nothing ran while capturing, and the host cannot touch memory in a capture.
        assert_eq!(be.executed(), 0);
        assert!(matches!(be.write(a.dev, &[0]), Err(BackendError::Capture(_))));
        assert!(matches!(be.sync(), Err(BackendError::Capture(_))));
        assert!(matches!(be.begin_graph(), Err(BackendError::Capture(_))));
        let g = be.end_graph().unwrap();
        assert_eq!(be.graph(g).unwrap().iter().map(Launch::name).collect::<Vec<_>>(), ["copy", "spk_sg_end"]);

        be.run_graph(g).unwrap();
        assert_eq!(be.executed(), 2);
        assert_eq!(be.mem().read(b.dev, 8).unwrap(), 7u64.to_le_bytes());
        let after = SpkStepCtl::from_bytes(&be.mem().read(ctl.dev, 512).unwrap());
        assert_eq!((after.k_drafts, after.rows, after.window_ids[1]), (1, 2, 41));
        assert_eq!(be.m2_counts()["spk_sg_end"], 1);
        assert!(be.run_graph(GraphId(9)).is_err());
        assert!(matches!(be.end_graph(), Err(BackendError::Capture(_))));
    }

    #[test]
    fn eager_calls_execute_at_once() {
        let mut be = RefM2::new();
        let ctl = be.alloc(512, MemClass::Control).unwrap();
        be.write(ctl.dev, &SpkStepCtl { k_drafts: 2, rows: 3, ..Default::default() }.to_bytes()).unwrap();
        let end = SpkSgArgs { ctls: ctl.dev, entries: 1, k: 0, flags: SPK_SG_ADVANCE, ..Default::default() };
        be.as_backend().sync().unwrap();
        be.launch_m2(&M2Call::SgEnd(end)).unwrap();
        let after = SpkStepCtl::from_bytes(&be.mem().read(ctl.dev, 512).unwrap());
        assert_eq!((after.k_drafts, after.rows), (0, 1));
        assert_eq!(be.executed(), 1);
    }
}

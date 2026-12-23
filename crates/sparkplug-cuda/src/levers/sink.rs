//! `LeverSink`: the adapter between a program that emits the 14 launcher families and a backend
//! that also has the M2 entry points.
//!
//! A bound architecture emits into `&mut dyn Backend` (seam S2). The sink is such a backend: it
//! forwards every call to the real one, except that
//!
//! * a K13 call tagged `SPK_M2_HEAD_DRAFT` with `SPK_HEAD_SCREEN` becomes
//!   `spk_m2_draft_head_screen` (L1);
//! * a K08 call on a weight of format `SPK_M2_FMT_MXFP4_W2T` becomes `spk_m2_mxfp4_w2_sparse` (L2);
//! * with L4 on, the three runs of [`super::l4_fusion`] become their fused call.
//!
//! Fusion looks ahead at most two calls; anything else the program does (a copy, a sync, a host
//! write) first sends what is pending, so order is preserved exactly.
use sparkplug_core::backend::*;
use sparkplug_core::error::{ArchError, BackendError};
use sparkplug_core::weights::HostRegion;

use super::l4_fusion::{classify, Fusion};
use super::{Levers, SPK_M2_FMT_MXFP4_W2T, SPK_M2_HEAD_DRAFT};
use crate::step_graph::launch::{M2Backend, M2Call, OwnedCall};

/// What a sink did to one launch list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SinkStats {
    /// Launcher calls the program emitted.
    pub emitted: u32,
    /// Launches handed to the backend (kernel calls and M2 calls).
    pub launched: u32,
    pub router_latent: u32,
    pub dsa_select: u32,
    pub experts_latent_up: u32,
    pub draft_screen: u32,
    pub sparse_w2: u32,
}

impl SinkStats {
    /// Launches the fusions of L4 removed.
    pub fn fused_away(&self) -> u32 {
        self.router_latent + 2 * self.dsa_select + self.experts_latent_up
    }
}

pub struct LeverSink<'a> {
    inner: &'a mut dyn M2Backend,
    levers: Levers,
    /// Calls held back because they may start a fused run.
    pending: Vec<OwnedCall>,
    /// What went wrong in `free`, which cannot say so: the next launch or flush returns it.
    failed: Option<BackendError>,
    stats: SinkStats,
}

impl<'a> LeverSink<'a> {
    /// Runs `emit` against a sink over `inner` and sends whatever is still pending afterwards.
    /// On an error nothing more is launched.
    pub fn with<R>(
        inner: &'a mut dyn M2Backend,
        levers: Levers,
        emit: impl FnOnce(&mut dyn Backend) -> Result<R, ArchError>,
    ) -> Result<(R, SinkStats), ArchError> {
        let mut sink = LeverSink { inner, levers, pending: Vec::with_capacity(3), failed: None, stats: SinkStats::default() };
        let out = emit(&mut sink)?;
        sink.flush()?;
        Ok((out, sink.stats))
    }

    /// One call that is not part of a fused run: routed to its M2 entry point or forwarded.
    fn single(&mut self, c: &OwnedCall) -> Result<(), BackendError> {
        self.stats.launched += 1;
        match c {
            OwnedCall::HeadScreen(a) if a.reserved == SPK_M2_HEAD_DRAFT && a.ops & SPK_HEAD_SCREEN != 0 => {
                self.stats.draft_screen += 1;
                self.inner.launch_m2(&M2Call::DraftHeadScreen(SpkHeadArgs { reserved: 0, ..*a }))
            }
            OwnedCall::Mxfp4Moe(a) if a.experts.format == SPK_M2_FMT_MXFP4_W2T => {
                self.stats.sparse_w2 += 1;
                self.inner.launch_m2(&M2Call::SparseW2(*a))
            }
            other => self.inner.launch(&other.as_call()),
        }
    }

    /// Sends the pending calls unfused.
    fn flush(&mut self) -> Result<(), BackendError> {
        self.failed.take().map_or(Ok(()), Err)?;
        for c in std::mem::take(&mut self.pending) {
            self.single(&c)?;
        }
        Ok(())
    }

    fn push(&mut self, c: OwnedCall) -> Result<(), BackendError> {
        self.pending.push(c);
        loop {
            match classify(&self.pending) {
                Fusion::Complete(call) => {
                    self.pending.clear();
                    self.stats.launched += 1;
                    match call {
                        M2Call::RouterLatent(..) => self.stats.router_latent += 1,
                        M2Call::DsaSelect(..) => self.stats.dsa_select += 1,
                        _ => self.stats.experts_latent_up += 1,
                    }
                    return self.inner.launch_m2(&call);
                }
                Fusion::Prefix => return Ok(()),
                Fusion::None => {
                    // The oldest pending call starts nothing: send it and look at the rest again.
                    let first = self.pending.remove(0);
                    self.single(&first)?;
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                }
            }
        }
    }
}

impl Backend for LeverSink<'_> {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.failed = self.flush().err();
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.failed.take().map_or(Ok(()), Err)?;
        self.stats.emitted += 1;
        let c = OwnedCall::of(call);
        if self.levers.l4_fusion {
            self.push(c)
        } else {
            self.single(&c)
        }
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.fork()
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.join()
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        if let Err(e) = self.flush() {
            self.abort_graph();
            return Err(e);
        }
        self.inner.end_graph()
    }
    fn abort_graph(&mut self) {
        self.pending.clear();
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.read(src, out)
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.inner.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_ptr(dev, bytes)
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        self.flush()?;
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.flush()?;
        self.inner.stream_read(dev, bytes)
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.flush()?;
        self.inner.stream_copy(dst, src, bytes)
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.flush()?;
        self.inner.crc32c(dev, bytes)
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_core::weights::TensorFormat;

    use super::*;
    use crate::step_graph::launch::Launch;
    use crate::step_graph::reference::RefM2;

    /// The launch list a sink produces for `emit`, captured (never executed) on the oracle.
    fn list(levers: Levers, emit: impl FnOnce(&mut dyn Backend) -> Result<(), ArchError>) -> (Vec<&'static str>, SinkStats) {
        let mut be = RefM2::new();
        be.begin_graph().unwrap();
        let ((), stats) = LeverSink::with(&mut be, levers, emit).unwrap();
        let g = be.end_graph().unwrap();
        (be.graph(g).unwrap().iter().map(Launch::name).collect(), stats)
    }

    fn moe_and_dsa(sink: &mut dyn Backend) -> Result<(), ArchError> {
        let router = SpkRouterArgs { x: 0x100, rows: 1, ..Default::default() };
        let down = SpkLinearArgs { x: 0x100, y: 0x200, rows: 1, ..Default::default() };
        let experts = SpkExpertArgs { a: 0x200, out: 0x300, rows: 1, ..Default::default() };
        let up = SpkLinearArgs { x: 0x300, y: 0x400, rows: 1, ..Default::default() };
        let mut idx = SpkDsaIndexArgs { x_ln: 0x500, q_idx: 0x600, ops: SPK_DSA_APPEND, rows: 1, ..Default::default() };
        let wq = SpkLinearArgs { x: 0x500, y: 0x600, rows: 1, ..Default::default() };
        sink.launch(&KernelCall::ResidNorm(&SpkResidNormArgs::default()))?;
        sink.launch(&KernelCall::RouterTopk(&router))?;
        sink.launch(&KernelCall::LinearDecode(&down))?;
        sink.launch(&KernelCall::W25Decode(&experts))?;
        sink.launch(&KernelCall::LinearDecode(&up))?;
        sink.launch(&KernelCall::DsaIndex(&idx))?;
        sink.launch(&KernelCall::LinearDecode(&wq))?;
        idx.ops = SPK_DSA_TOPK;
        sink.launch(&KernelCall::DsaIndex(&idx))?;
        sink.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs::default()))?;
        Ok(())
    }

    #[test]
    fn without_levers_the_list_is_the_programs() {
        let (names, stats) = list(Levers::NONE, moe_and_dsa);
        assert_eq!(names, ["K02", "K05", "K03", "K06", "K03", "K11", "K03", "K11", "K12"]);
        assert_eq!((stats.emitted, stats.launched, stats.fused_away()), (9, 9, 0));
    }

    #[test]
    fn fusion_replaces_the_three_runs() {
        let (names, stats) = list(Levers { l4_fusion: true }, moe_and_dsa);
        assert_eq!(names, ["K02", "spk_m2_router_latent", "spk_m2_experts_latent_up", "spk_m2_dsa_select", "K12"]);
        assert_eq!((stats.emitted, stats.launched, stats.fused_away()), (9, 5, 4));
        assert_eq!((stats.router_latent, stats.dsa_select, stats.experts_latent_up), (1, 1, 1));
    }

    #[test]
    fn a_run_that_does_not_complete_is_sent_as_it_was() {
        // The append is followed by a projection of something else, then by an unrelated copy.
        let (names, stats) = list(Levers::ALL, |sink| {
            let idx = SpkDsaIndexArgs { x_ln: 0x500, q_idx: 0x600, ops: SPK_DSA_APPEND, rows: 1, ..Default::default() };
            sink.launch(&KernelCall::DsaIndex(&idx))?;
            sink.launch(&KernelCall::LinearDecode(&SpkLinearArgs { x: 0x700, y: 0x600, rows: 1, ..Default::default() }))?;
            sink.launch(&KernelCall::RouterTopk(&SpkRouterArgs { x: 0x100, rows: 1, ..Default::default() }))?;
            sink.copy(BufSlice { dev: 0x10, bytes: 8 }, BufSlice { dev: 0x20, bytes: 8 })?;
            // A matching pair right behind a pending call that turns out to start nothing.
            sink.launch(&KernelCall::RouterTopk(&SpkRouterArgs { x: 0x900, rows: 1, ..Default::default() }))?;
            sink.launch(&KernelCall::RouterTopk(&SpkRouterArgs { x: 0x100, rows: 1, ..Default::default() }))?;
            sink.launch(&KernelCall::LinearDecode(&SpkLinearArgs { x: 0x100, y: 0x200, rows: 1, ..Default::default() }))?;
            // Left pending at the end of the list.
            sink.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { out: 0x300, rows: 1, ..Default::default() }))?;
            Ok(())
        });
        assert_eq!(names, ["K11", "K03", "K05", "copy", "K05", "spk_m2_router_latent", "K08"]);
        assert_eq!((stats.emitted, stats.launched), (7, 6));
    }

    #[test]
    fn prefill_calls_are_never_fused() {
        let (names, _) = list(Levers::ALL, |sink| {
            sink.launch(&KernelCall::RouterTopk(&SpkRouterArgs { x: 0x100, rows: 64, ..Default::default() }))?;
            sink.launch(&KernelCall::LinearPrefill(&SpkLinearArgs { x: 0x100, y: 0x200, rows: 64, ..Default::default() }))?;
            sink.launch(&KernelCall::W25Prefill(&SpkExpertArgs { out: 0x300, rows: 64, ..Default::default() }))?;
            sink.launch(&KernelCall::LinearPrefill(&SpkLinearArgs { x: 0x300, y: 0x400, rows: 64, ..Default::default() }))?;
            sink.launch(&KernelCall::GdpPrefill(&SpkGdpPrefillArgs::default()))?;
            Ok(())
        });
        assert_eq!(names, ["K05", "K04", "K07", "K04", "K10"]);
    }

    #[test]
    fn single_calls_are_routed_to_their_entry_points() {
        let emit = |sink: &mut dyn Backend| {
            sink.launch(&KernelCall::GdpDecode(&SpkGdpDecodeArgs { rows: 3, ..Default::default() }))?;
            sink.launch(&KernelCall::HeadScreen(&SpkHeadArgs { ops: SPK_HEAD_SCREEN | SPK_HEAD_ARGMAX, reserved: SPK_M2_HEAD_DRAFT, ..Default::default() }))?;
            sink.launch(&KernelCall::HeadScreen(&SpkHeadArgs { ops: SPK_HEAD_FULL, ..Default::default() }))?;
            let w2t = SpkWeight { format: SPK_M2_FMT_MXFP4_W2T, ..Default::default() };
            sink.launch(&KernelCall::Mxfp4Moe(&SpkExpertArgs { experts: w2t, ..Default::default() }))?;
            Ok(())
        };
        for levers in [Levers::NONE, Levers::ALL] {
            let (names, stats) = list(levers, emit);
            assert_eq!(names, ["K09", "spk_m2_draft_head_screen", "K13", "spk_m2_mxfp4_w2_sparse"]);
            assert_eq!((stats.draft_screen, stats.sparse_w2), (1, 1));
        }
    }

    /// A router call, which a sink with L4 holds back, and its input.
    fn router(be: &mut RefM2) -> (SpkRouterArgs, Buf) {
        let mut alloc = |bytes| be.alloc(bytes, MemClass::Scratch).unwrap();
        let (gate, bias, x, ids, weights) = (alloc(4), alloc(8), alloc(2), alloc(4), alloc(4));
        let gate = SpkWeight { dev: gate.dev, bytes: 4, stride_bytes: 2, format: TensorFormat::RawBf16 as u32, n: 2, k: 1, ..Default::default() };
        (SpkRouterArgs { gate, bias: bias.dev, x: x.dev, ids: ids.dev, weights: weights.dev, top_k: 1, rows: 1, ..Default::default() }, x)
    }

    /// A launch that is held back comes before whatever the program does next: also before its memory goes.
    #[test]
    fn a_held_launch_comes_before_everything_else() {
        type Op = fn(&mut LeverSink, Buf) -> Result<(), BackendError>;
        let ops: [(&str, Op); 14] = [
            ("free", |s, x| {
                s.free(x);
                Ok(())
            }),
            ("release", |s, x| s.release(HostRegion { addr: x.dev, bytes: x.bytes })),
            ("copy", |s, x| s.copy(x.all(), x.all())),
            ("write", |s, x| s.write(x.dev, &[0; 2])),
            ("read", |s, x| s.read(x.dev, &mut [0; 2])),
            ("sync", |s, _| s.sync()),
            ("fork", |s, _| s.fork()),
            ("lane", |s, _| s.lane(true)),
            ("join", |s, _| s.join()),
            ("begin_graph", |s, _| s.begin_graph()),
            ("run_graph", |s, _| s.run_graph(GraphId(0))),
            ("stream_read", |s, x| s.stream_read(x.dev, 2).map(drop)),
            ("stream_copy", |s, x| s.stream_copy(x.dev, x.dev, 2).map(drop)),
            ("crc32c", |s, x| s.crc32c(x.dev, 2).map(drop)),
        ];
        for (what, op) in ops {
            let mut be = RefM2::new();
            be.begin_graph().unwrap();
            be.end_graph().unwrap();
            let (call, x) = router(&mut be);
            let mut sink = LeverSink { inner: &mut be, levers: Levers::ALL, pending: vec![], failed: None, stats: SinkStats::default() };
            sink.launch(&KernelCall::RouterTopk(&call)).unwrap();
            assert_eq!((sink.pending.len(), sink.stats.launched), (1, 0), "{what}");
            op(&mut sink, x).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!((sink.pending.len(), sink.stats.launched, sink.failed.as_ref()), (0, 1, None), "{what}");
            assert_eq!(be.family_counts()["K05"], 1, "{what}");
        }
    }

    #[test]
    fn a_held_launch_that_fails_in_free_is_reported() {
        for launches_again in [false, true] {
            let mut be = RefM2::new();
            let (call, x) = router(&mut be);
            let bad = SpkRouterArgs { x: 0x10, ..call };
            let r = LeverSink::with(&mut be, Levers::ALL, |sink| {
                sink.launch(&KernelCall::RouterTopk(&bad))?;
                sink.free(x);
                if launches_again {
                    // One that would not be held back.
                    sink.launch(&KernelCall::ResidNorm(&SpkResidNormArgs::default()))?;
                }
                Ok(())
            });
            assert!(matches!(r, Err(ArchError::Backend(BackendError::Invalid(why))) if why.contains("0x10")), "{launches_again}");
            assert_eq!(be.executed(), 1);
        }
    }

    #[test]
    fn an_error_of_the_program_launches_nothing_more() {
        let mut be = RefM2::new();
        be.begin_graph().unwrap();
        let r: Result<((), SinkStats), ArchError> = LeverSink::with(&mut be, Levers::ALL, |sink| {
            sink.launch(&KernelCall::RouterTopk(&SpkRouterArgs { x: 0x100, rows: 1, ..Default::default() }))?;
            Err(ArchError::Unsupported("no drafter".into()))
        });
        assert!(matches!(r, Err(ArchError::Unsupported(_))));
        let g = be.end_graph().unwrap();
        assert!(be.graph(g).unwrap().is_empty());
    }
}

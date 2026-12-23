//! The lanes of a fork (ADR-013 §3) through the real Device and rt.cpp: what the two streams are given, and
//! what comes of it on a device that runs them in any order that allows.
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use sparkplug_core::backend::lanes::ir::{Node, Program};
use sparkplug_core::backend::lanes::touches;
use sparkplug_core::backend::lanes::validate::validate;
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, Precapture, RouterConfig};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;

use super::*;

unsafe extern "C" {
    safe fn fail_next_record();
    fn next_op(out: *mut [i32; 3]) -> bool;
}

/// The two streams of the stub.
const STREAM: i32 = 1;
const SIDE: i32 = 2;

/// Something the shim gave a stream: `StreamOp` in `cuda_runtime.h`, with the event or the graph it is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Launch,
    Record(i32),
    Wait(i32),
    Copy,
    Sync,
    Begin,
    End(i32),
    Graph(i32),
}

/// What the shim gave the streams since the last call, in issue order.
fn given() -> Vec<(i32, Op)> {
    let next = || {
        let mut op = [0; 3];
        // SAFETY: a StreamOp is three ints.
        unsafe { next_op(&mut op) }.then_some(op)
    };
    let named = |[kind, stream, at]: [i32; 3]| {
        let ops = [Op::Launch, Op::Record(at), Op::Wait(at), Op::Copy, Op::Sync, Op::Begin, Op::End(at), Op::Graph(at)];
        (stream, ops[kind as usize])
    };
    std::iter::from_fn(next).map(named).collect()
}

fn launch(d: &mut Device) {
    d.launch(&KernelCall::ResidNorm(&SpkResidNormArgs::default())).unwrap();
}

/// The fork's event is recorded behind all that was launched before it, and the side lane waits for it before
/// it launches anything. The join's is recorded behind all of the side lane, and the stream waits for it before
/// it launches anything more. So it stays when the pool of events has gone round, in a capture and outside.
#[test]
fn the_side_lane_waits_for_the_fork_and_the_stream_for_the_join() {
    let mut d = Device::create().unwrap();
    for i in 0..20 {
        let captured = i % 2 == 1;
        if captured {
            d.begin_graph().unwrap();
        }
        given();
        launch(&mut d);
        side(&mut d);
        launch(&mut d);
        d.lane(false).unwrap();
        launch(&mut d);
        d.join().unwrap();
        launch(&mut d);
        let ops = given();
        let (Op::Record(fork), Op::Record(join)) = (ops[1].1, ops[5].1) else { panic!("{ops:?}") };
        assert_ne!(fork, join);
        let before = [(STREAM, Op::Launch), (STREAM, Op::Record(fork)), (SIDE, Op::Wait(fork))];
        let beside = [(SIDE, Op::Launch), (STREAM, Op::Launch)];
        let behind = [(SIDE, Op::Record(join)), (STREAM, Op::Wait(join)), (STREAM, Op::Launch)];
        assert_eq!(ops, [&before[..], &beside, &behind].concat());
        if captured {
            d.end_graph().unwrap();
        }
    }
}

/// A fork or a join that fails has changed nothing, and leaves no CUDA error that the next launch would report as
/// its own. In a capture that is what fails, and not the device: the program can run without one.
#[test]
fn a_fork_or_join_that_fails_changes_nothing() {
    let mut d = Device::create().unwrap();
    for (captured, fail) in [false, true].into_iter().flat_map(|c| [(c, fail_next_record as extern "C" fn()), (c, fail_next_wait)]) {
        let failed = |r: Result<(), BackendError>, what: &str| match r {
            Err(BackendError::Capture(why)) if captured => assert!(why.contains(what), "{why}"),
            Err(BackendError::Device(why)) if !captured => assert!(why.contains(what), "{why}"),
            r => panic!("{r:?}"),
        };
        if captured {
            d.begin_graph().unwrap();
        }
        fail();
        failed(d.fork(), "the fork's event: injected error");
        launch(&mut d);
        assert!(d.lane(true).is_err() && d.join().is_err());
        side(&mut d);
        fail();
        failed(d.join(), "the join's event: injected error");
        given();
        launch(&mut d);
        assert_eq!(given(), [(SIDE, Op::Launch)]);
        d.join().unwrap();
        if captured {
            d.end_graph().unwrap();
        }
        eager(&mut d);
    }
}

/// The shim holds the order of the calls by itself: Device refuses most of these before they get there.
#[test]
fn the_shim_refuses_lanes_out_of_order() {
    let mut d = Device::create().unwrap();
    d.begin_graph().unwrap();
    d.end_graph().unwrap();
    let (rt, graph) = (d.rt, d.graphs[0][0]);
    given();
    // SAFETY: the device owns the live test runtime and its graph.
    unsafe {
        assert_eq!([ffi::spk_rt_lane(rt, 1), ffi::spk_rt_join(rt)], [SPK_E_INVALID; 2]);
        assert_eq!([ffi::spk_rt_lane(rt, 0), ffi::spk_rt_fork(rt)], [SPK_OK; 2]);
        assert_eq!([ffi::spk_rt_fork(rt), ffi::spk_rt_graph_launch(rt, graph)], [SPK_E_INVALID; 2]);
        assert_eq!([ffi::spk_rt_graph_begin(rt), ffi::spk_rt_join(rt)], [SPK_E_CAPTURE, SPK_OK]);
    }
    assert_eq!(given().len(), 4, "one fork and one join");
}

/// Inside a fork the stream does not wait for the side lane. A copy is ordered with the lane it is made in, and
/// memory that goes away waits for both.
#[test]
fn copies_and_memory_mind_the_side_lane() {
    let mut d = Device::create().unwrap();
    let buf = d.alloc(16, MemClass::Scratch).unwrap();
    side(&mut d);
    given();
    d.copy(buf.slice(0, 8), buf.slice(8, 8)).unwrap();
    assert_eq!(given(), [(SIDE, Op::Copy)]);
    let both = [(SIDE, Op::Sync), (STREAM, Op::Sync)];
    // SAFETY: the stub has no registration to take back, and says so after it waited.
    assert_eq!(unsafe { ffi::spk_rt_unregister(d.rt, buf.dev as *mut c_void) }, SPK_E_CUDA);
    assert_eq!(given(), both);
    d.free(buf);
    assert_eq!(given(), both);
    d.join().unwrap();
}

/// What a stream has to do.
// Most of it is launches, so there is little to gain from a box for them.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
enum Work {
    Launch(OwnedCall),
    Record(i32),
    Wait(i32),
    Graph(i32),
}

/// What was seen of the lanes while an engine ran.
#[derive(Default)]
struct Seen {
    /// Forks that ran, and those of them in a graph.
    forks: usize,
    captured: usize,
    /// What [`validate`] had against the work of the streams.
    problems: Vec<String>,
}

/// A device of two streams. The real Device and rt.cpp give them their work, and the reference kernels do it: none
/// before the host waits for it, and then in an order made up from all that the records and waits allow.
struct TwoStreams {
    device: Device,
    kernels: ReferenceBackend,
    seed: u64,
    /// No stream waits for an event.
    deaf: bool,
    /// No fork can be captured.
    uncapturable: bool,
    work: Vec<(i32, Work)>,
    capture: Option<Vec<(i32, Work)>>,
    graphs: HashMap<i32, Vec<(i32, Work)>>,
    seen: Arc<Mutex<Seen>>,
}

impl TwoStreams {
    fn new(seed: u64) -> TwoStreams {
        let (device, kernels) = (Device::create().unwrap(), ReferenceBackend::new());
        let seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        TwoStreams { device, kernels, seed, deaf: false, uncapturable: false, work: vec![], capture: None, graphs: HashMap::new(), seen: Arc::default() }
    }

    /// Queues what the shim gave the streams for `call`: one launch or, where the device takes a batch entry by
    /// entry, one for each.
    fn queue(&mut self, call: Option<&KernelCall<'_>>) {
        let mut call = call.map(OwnedCall::of);
        for (stream, op) in given() {
            let work = match op {
                Op::Launch => match call.take() {
                    Some(c) => Work::Launch(c),
                    None => continue,
                },
                Op::Record(e) => Work::Record(e),
                Op::Wait(e) if !self.deaf => Work::Wait(e),
                Op::Graph(g) => Work::Graph(g),
                Op::Wait(_) | Op::Copy | Op::Sync => continue,
                Op::Begin => {
                    self.capture = Some(vec![]);
                    continue;
                }
                Op::End(g) => {
                    self.graphs.insert(g, self.capture.take().unwrap());
                    continue;
                }
            };
            self.capture.as_mut().unwrap_or(&mut self.work).push((stream, work));
        }
    }

    /// Holds the work of the streams to the validator. A launch the gate does not know may touch anything.
    fn check(&self, work: &[(i32, Work)]) {
        let mut p = Program::new();
        let all = [p.resource("memory", Dev::MAX), p.resource("state", Dev::MAX)].map(|r| p.all(r));
        let anything = |what| all.into_iter().fold(Node::new(what, "any"), Node::updates);
        p.stream();
        p.events = 1 + work.iter().map(|(_, w)| if let Work::Record(e) | Work::Wait(e) = w { *e as usize } else { 0 }).max().unwrap_or(0);
        for &(stream, w) in work {
            let s = (stream - STREAM) as usize;
            match w {
                Work::Launch(c) => _ = p.launch(s, touches(&c.as_call()).unwrap_or_else(|| anything(c.family()))),
                Work::Graph(_) => _ = p.launch(s, anything("a graph")),
                Work::Record(e) => p.record(s, e as usize),
                Work::Wait(e) => p.wait(s, e as usize),
            }
        }
        let found = validate(&p).violations;
        self.seen.lock().unwrap().problems.extend(found.iter().map(|v| v.explain(&p)));
    }

    /// Something that can run now: the next in its stream and, if it waits, behind the last record of its event
    /// that was made before the wait was. A wait for an event that nothing recorded is none.
    fn next(&mut self, work: &[(i32, Work)], done: &[bool]) -> Option<usize> {
        let ready = |stream| {
            let i = (0..work.len()).find(|&i| work[i].0 == stream && !done[i])?;
            let Work::Wait(e) = work[i].1 else { return Some(i) };
            let record = work[..i].iter().rposition(|(_, w)| matches!(w, Work::Record(r) if *r == e));
            record.is_none_or(|r| done[r]).then_some(i)
        };
        let (origin, side) = (ready(STREAM), ready(SIDE));
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        if self.seed & 1 == 0 {
            origin.or(side)
        } else {
            side.or(origin)
        }
    }

    fn run(&mut self, work: &[(i32, Work)], captured: bool) -> Result<(), BackendError> {
        self.check(work);
        let forks = work.iter().filter(|(s, w)| (*s, matches!(w, Work::Record(_))) == (STREAM, true)).count();
        let mut seen = self.seen.lock().unwrap();
        seen.forks += forks;
        seen.captured += if captured { forks } else { 0 };
        drop(seen);
        let mut done = vec![false; work.len()];
        while let Some(i) = self.next(work, &done) {
            match work[i].1 {
                Work::Launch(c) => self.kernels.launch(&c.as_call())?,
                Work::Graph(g) => self.run(&self.graphs[&g].clone(), true)?,
                Work::Record(_) | Work::Wait(_) => {}
            }
            done[i] = true;
        }
        assert!(done.iter().all(|d| *d), "the streams wait for each other");
        Ok(())
    }

    /// The host waits: all work is done.
    fn finish(&mut self) -> Result<(), BackendError> {
        let work = std::mem::take(&mut self.work);
        self.run(&work, false)
    }
}

impl Backend for TwoStreams {
    fn caps(&self) -> &DeviceCaps {
        self.device.caps()
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let r = self.device.launch(call);
        self.queue(Some(call));
        r
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        if self.uncapturable && self.capture.is_some() {
            fail_next_wait();
        }
        let r = self.device.fork();
        self.queue(None);
        r
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.device.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        let r = self.device.join();
        self.queue(None);
        r
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        let r = self.device.begin_graph();
        self.queue(None);
        r
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        let r = self.device.end_graph();
        self.queue(None);
        r
    }
    fn abort_graph(&mut self) {
        self.device.abort_graph();
        self.queue(None);
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let r = self.device.run_graph(g);
        self.queue(None);
        r
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.device.sync()?;
        self.finish()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.kernels.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        let _ = self.finish();
        self.kernels.free(buf);
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.kernels.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.finish()?;
        self.kernels.copy(dst, src)
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.finish()?;
        self.kernels.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.finish()?;
        self.kernels.read(src, out)
    }
}

/// The tokens of two requests that decode side by side, with two drafts each.
fn generate(recipe: RecipeId, dual_stream: bool, precapture: Precapture, mut backend: impl Backend + 'static) -> Vec<Vec<TokenId>> {
    static MADE: [OnceLock<Vec<u8>>; 2] = [const { OnceLock::new() }; 2];
    let artifact = MADE[(recipe == RecipeId::MXFP4) as usize].get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 7, recipe).unwrap();
        std::fs::read(&report.output).unwrap()
    });
    let store = Arc::new(MemStore::from_bytes(artifact).unwrap());
    let arch = arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let pool = PoolConfig { slots: 2, capacity_tokens: 64, checkpoint_budget: 1 << 16, turn_keep: 1 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let cfg = EngineConfig { max_context: 64, max_prefill_rows: 16, max_concurrency: 2, default_k: 2, dual_stream, precapture, ..Default::default() };
    let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap();
    let request = |i: u32| {
        let prompt = (0..24).map(|t| if t == 0 { 1 } else { 20 + (t * (7 + i)) % 400 }).collect();
        engine.submit(GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt, 16) }).unwrap()
    };
    [request(0), request(1)].map(|g| emitted_tokens(&g.collect_blocking())).into()
}

/// The program, its gate, Device and rt.cpp together: whatever order the device runs two streams in, the tokens
/// are those of one stream on the reference. The steps run launch by launch, or as graphs, or launch by launch
/// because their forks could not be captured.
#[test]
fn two_streams_generate_the_tokens_of_one() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let one = generate(recipe, false, Precapture::None, ReferenceBackend::new());
        assert_eq!(one.iter().map(Vec::len).collect::<Vec<_>>(), [16; 2]);
        for (precapture, uncapturable) in [(Precapture::None, false), (Precapture::Default, false), (Precapture::Default, true)] {
            for seed in 1..=4 {
                let at = format!("{}, {precapture:?}, uncapturable {uncapturable}, seed {seed}", recipe.name());
                let device = TwoStreams { uncapturable, ..TwoStreams::new(seed) };
                let seen = device.seen.clone();
                assert_eq!(generate(recipe, true, precapture, device), one, "{at}");
                let seen = seen.lock().unwrap();
                assert_eq!(seen.problems, Vec::<String>::new(), "{at}");
                // A fork for the block with experts and one for each draft, of five steps or more.
                assert!(seen.forks >= 5 * 3, "{at}: {} forks", seen.forks);
                assert_eq!(seen.captured, if precapture == Precapture::Default && !uncapturable { seen.forks } else { 0 }, "{at}");
            }
        }
    }
}

/// It is the events that keep them so: on a device that does not wait for them the validator finds the races, and
/// the tokens are others.
#[test]
fn without_the_events_two_streams_generate_other_tokens() {
    let one = generate(RecipeId::MXFP4, false, Precapture::None, ReferenceBackend::new());
    let mut others = 0;
    for seed in 1..=4 {
        let device = TwoStreams { deaf: true, ..TwoStreams::new(seed) };
        let seen = device.seen.clone();
        others += (generate(RecipeId::MXFP4, true, Precapture::Default, device) != one) as u32;
        assert!(!seen.lock().unwrap().problems.is_empty());
    }
    assert!(others > 0);
}

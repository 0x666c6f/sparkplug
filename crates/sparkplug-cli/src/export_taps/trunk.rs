//! The trunk as an export reads it (ADR-013 §2.1, §8.4): the engine itself, on a backend that hands out what three
//! of its launches leave behind.
//!
//! A tap is no launch of its own. The first two are what K02 reads for the mixers of the blocks behind the tapped
//! layers (`xa`), the third is the final readout (`fin`), and the engine computes all three for every row, whatever
//! it is asked. So the program stays as it is: [`TapBackend`] reads the three buffers once the launches that fill
//! them have run, and has K13, the head of every decode step, make the teacher's logits of the readouts. It asks
//! nothing of a backend but `launch` and `read`, so it is the same on the reference backend and on a device.
use std::io;
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkplug_core::backend::{
    Backend, Buf, BufSlice, DemandMemoryStats, DenseCall, Dev, DeviceCaps, ExpertRing, GraphId, KernelCall, MemClass, SpkColumnsStats, SpkDeviceInfo,
    SpkHeadArgs, SpkResidNormArgs, SpkS2Stats, SpkWeight, StreamRead, EXACT_WINDOW_ROWS, SPK_HEAD_FULL, SPK_RN_READ_A, SPK_ROWS_ALL,
};
use sparkplug_core::backend_v3::{V3Call, V3Op};
use sparkplug_core::engine::{Engine, Event, GenerateRequest, Generation};
use sparkplug_core::error::BackendError;
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::state::CachePolicy;
use sparkplug_core::tree::TreeCall;
use sparkplug_core::weights::{HostRegion, TensorRole, WeightStore};
use sparkplug_eagle3::{TapPrefillProvider, TapRowSink};
use sparkplug_models::hybrid::spk_weight;

use super::streams;
use crate::fail::{message_of, Fail, Result, INVALID_ARTIFACT};

/// Rows that are captured and not written yet. A row has the logits of a whole vocabulary, half a megabyte of them
/// for the model this is made for, so the engine waits for the writer.
const ROWS_AHEAD: usize = 8;

/// How long the writer waits for a row before it asks whether the request has ended without one.
const PATIENCE: Duration = Duration::from_millis(20);

/// One position of a sequence: three raw BF16 vectors in layer order, and the logits of every token.
struct Row {
    taps: Vec<u16>,
    logits: Vec<f32>,
}

/// The sequence that the engine reads now.
struct Job {
    /// Rows that it still has.
    left: usize,
    rows: SyncSender<std::result::Result<Row, String>>,
}

/// Where a request leaves its sequence for the backend, and the backend takes it from.
type Slot = Arc<Mutex<Option<Job>>>;

/// What marks the three reads, and what the head needs: all of it addresses of the weights where they are.
#[derive(Debug, Clone, Copy)]
struct Probe {
    layers: [u16; 3],
    /// The norm weights of the mixer reads behind the first two layers, and of the final readout. A K02 launch reads
    /// with one of them, and nothing else does.
    norms: [Dev; 3],
    head: SpkWeight,
    d_model: usize,
    vocab: usize,
}

impl Probe {
    fn of(store: &dyn WeightStore, layers: [u16; 3]) -> Result<Probe> {
        let found = |role, layer: Option<u16>| {
            store.tensor(role, layer).map_err(|e| Fail::new(INVALID_ARTIFACT, format!("{role:?} of layer {layer:?}, which the capture reads: {e}")))
        };
        // The output of a layer is what the next block's mixer reads.
        let mixer = |layer: u16| Ok::<_, Fail>(found(TensorRole::ResidMixerNorm, Some(layer + 1))?.device_addr);
        let norms = [mixer(layers[0])?, mixer(layers[1])?, found(TensorRole::FinalNorm, None)?.device_addr];
        let head = spk_weight(&found(TensorRole::HeadInt4, None)?);
        let distinct = norms[0] != norms[1] && norms[1] != norms[2] && norms[0] != norms[2];
        if !distinct || norms.contains(&0) || head.dev == 0 || head.n == 0 || head.k == 0 {
            return Err(Fail::new(INVALID_ARTIFACT, "the norms of the tapped layers and the head have no places of their own in memory"));
        }
        Ok(Probe { layers, norms, head, d_model: head.k as usize, vocab: head.n as usize })
    }
}

/// A backend that the engine runs on as on the one inside, and that reads the taps of the rows of a [`Job`].
pub struct TapBackend {
    inner: Box<dyn Backend>,
    probe: Probe,
    slot: Slot,
    /// The first two taps of the pass that runs, each as BF16 `[rows, d]`, until its readout is there.
    mixer: [Vec<u8>; 2],
    /// Room for the logits of [`EXACT_WINDOW_ROWS`] rows, made with the first of them.
    logits: Option<Buf>,
    /// `--streams-after`: the wide residual behind some layers, beside the shards.
    streams: Option<streams::Dump>,
}

impl TapBackend {
    fn bf16_rows(&mut self, at: Dev, rows: usize) -> std::result::Result<Vec<u8>, BackendError> {
        let mut bytes = vec![0; rows * self.probe.d_model * 2];
        self.inner.read(at, &mut bytes)?;
        Ok(bytes)
    }

    /// After a K02 launch that has run: writes the streams it left, if they are asked for and a sequence is exported.
    fn streamed(&mut self, a: &SpkResidNormArgs) -> std::result::Result<(), BackendError> {
        let Some(dump) = self.streams.as_mut() else { return Ok(()) };
        if self.slot.lock().unwrap().is_none() {
            return Ok(());
        }
        if let Err(why) = dump.after(a, self.inner.as_mut())? {
            // As with a readout that fails: the writer hears why, and the engine goes on.
            if let Some(job) = self.slot.lock().unwrap().take() {
                let _ = job.rows.send(Err(why));
            }
        }
        Ok(())
    }

    /// After a K02 launch that has run: takes what it read, if that is a tap of the sequence that is exported.
    fn tapped(&mut self, a: &SpkResidNormArgs) -> std::result::Result<(), BackendError> {
        let Some(tap) = self.probe.norms.iter().position(|&norm| norm == a.weight_a).filter(|_| a.ops & SPK_RN_READ_A != 0) else { return Ok(()) };
        // Taken out, so that nobody waits for the lock while this waits for the writer.
        let Some(mut job) = self.slot.lock().unwrap().take() else { return Ok(()) };
        let rows = a.rows as usize;
        if tap < 2 {
            self.mixer[tap] = self.bf16_rows(a.out_a, rows)?;
        } else {
            let done = self.readout(&mut job, a.out_a, rows);
            self.mixer.iter_mut().for_each(Vec::clear);
            if let Err(why) = done? {
                // The writer hears why, if it still listens, and the engine goes on: the fault is not one of the device.
                let _ = job.rows.send(Err(why));
                return Ok(());
            }
            if job.left == 0 {
                return Ok(());
            }
        }
        *self.slot.lock().unwrap() = Some(job);
        Ok(())
    }

    /// The rows of a pass whose readouts are at `fin`: the logits of each, and all of it to the writer. The inner
    /// error is what is wrong with the pass, the outer one what the device refuses.
    fn readout(&mut self, job: &mut Job, fin: Dev, rows: usize) -> std::result::Result<std::result::Result<(), String>, BackendError> {
        let Probe { layers, head, d_model: d, vocab, .. } = self.probe;
        if let Some(tap) = self.mixer.iter().position(|taps| taps.len() != rows * d * 2) {
            return Ok(Err(format!(
                "a pass of {rows} rows has no mixer read behind layer {}: this program does not run the trunk as the capture knows it",
                layers[tap]
            )));
        }
        if rows > job.left {
            return Ok(Err(format!("the engine read {rows} rows where the sequence has {} left", job.left)));
        }
        let fins = self.bf16_rows(fin, rows)?;
        let chunk = EXACT_WINDOW_ROWS as usize;
        let room = match self.logits {
            Some(room) => room,
            None => *self.logits.insert(self.inner.alloc((chunk * vocab * 4) as u64, MemClass::Scratch)?),
        };
        let mut bytes = vec![0; chunk * vocab * 4];
        for first in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - first);
            // As a step asks for them, but for the control block: no row is chosen, and a logit that is no number is
            // the writer's to judge.
            let args = SpkHeadArgs {
                head,
                x: fin + (first * d * 2) as u64,
                logits: room.dev,
                ops: SPK_HEAD_FULL,
                rows: n as u32,
                row_sel: SPK_ROWS_ALL,
                ..Default::default()
            };
            self.inner.launch(&KernelCall::HeadScreen(&args))?;
            self.inner.read(room.dev, &mut bytes[..n * vocab * 4])?;
            for r in first..first + n {
                let part = |all: &[u8]| all[r * d * 2..(r + 1) * d * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<u16>>();
                let taps = [part(&self.mixer[0]), part(&self.mixer[1]), part(&fins)].concat();
                let logits = f32_slice(&bytes[(r - first) * vocab * 4..(r - first + 1) * vocab * 4]);
                if job.rows.send(Ok(Row { taps, logits })).is_err() {
                    return Ok(Err("the writer has gone".into()));
                }
                job.left -= 1;
            }
        }
        Ok(Ok(()))
    }
}

impl Drop for TapBackend {
    fn drop(&mut self) {
        if let Some(room) = self.logits.take() {
            self.inner.free(room);
        }
    }
}

/// Every call goes to the backend inside. A method that the trait gains has to be passed on here as well: what is
/// left at its default answers for a backend that this one is not.
impl Backend for TapBackend {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> std::result::Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    // Without these five the slots of `--on-demand-kv` would be allocated whole, whatever the memory plan says.
    fn alloc_demand(&mut self, bytes: u64, class: MemClass) -> std::result::Result<Buf, BackendError> {
        self.inner.alloc_demand(bytes, class)
    }
    fn commit_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> std::result::Result<(), BackendError> {
        self.inner.commit_range(buf, offset, bytes)
    }
    fn release_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> std::result::Result<(), BackendError> {
        self.inner.release_range(buf, offset, bytes)
    }
    fn zero_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> std::result::Result<(), BackendError> {
        self.inner.zero_range(buf, offset, bytes)
    }
    fn demand_memory_stats(&self) -> DemandMemoryStats {
        self.inner.demand_memory_stats()
    }
    fn graph_host_bytes(&self) -> u64 {
        self.inner.graph_host_bytes()
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> std::result::Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> std::result::Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> std::result::Result<(), BackendError> {
        self.inner.launch(call)?;
        match call {
            KernelCall::ResidNorm(a) => {
                // Before the readout, which lets go of a sequence with its last row.
                self.streamed(a)?;
                self.tapped(a)
            }
            _ => Ok(()),
        }
    }
    /// The replay of a graph shows no launch, and a launch that is captured has not run. So nothing is captured, and
    /// the engine runs its steps launch by launch.
    fn begin_graph(&mut self) -> std::result::Result<(), BackendError> {
        Err(BackendError::Unsupported("the tap capture reads what every launch leaves, as it runs".into()))
    }
    fn end_graph(&mut self) -> std::result::Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn abort_graph(&mut self) {
        self.inner.abort_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> std::result::Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> std::result::Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> std::result::Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> std::result::Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn fork(&mut self) -> std::result::Result<(), BackendError> {
        self.inner.fork()
    }
    fn lane(&mut self, side: bool) -> std::result::Result<(), BackendError> {
        self.inner.lane(side)
    }
    fn join(&mut self) -> std::result::Result<(), BackendError> {
        self.inner.join()
    }
    fn lanes_overlap(&self) -> bool {
        self.inner.lanes_overlap()
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.inner.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.inner.host_ptr(dev, bytes)
    }
    fn release(&mut self, region: HostRegion) -> std::result::Result<(), BackendError> {
        self.inner.release(region)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> std::result::Result<(), BackendError> {
        self.inner.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> std::result::Result<Option<StreamRead>, BackendError> {
        self.inner.stream_read(dev, bytes)
    }
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> std::result::Result<Option<StreamRead>, BackendError> {
        self.inner.stream_copy(dst, src, bytes)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn expert_ring(&self) -> Option<ExpertRing> {
        self.inner.expert_ring()
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> std::result::Result<Option<u32>, BackendError> {
        self.inner.crc32c(dev, bytes)
    }
    fn s2_pack(&mut self, experts: &SpkWeight, image: Dev, install: bool) -> std::result::Result<Option<SpkS2Stats>, BackendError> {
        self.inner.s2_pack(experts, image, install)
    }
    fn w2_columns(&mut self, experts: &SpkWeight, image: Dev, image_bytes: u64) -> std::result::Result<Option<SpkColumnsStats>, BackendError> {
        self.inner.w2_columns(experts, image, image_bytes)
    }
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> std::result::Result<bool, BackendError> {
        self.inner.prefill_fp8(scratch, bytes)
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.inner.pages_named(arrays, names)
    }
    fn has_dense_kernels(&self) -> bool {
        self.inner.has_dense_kernels()
    }
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> std::result::Result<(), BackendError> {
        self.inner.launch_dense(call)
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
    fn has_tree_kernels(&self) -> bool {
        self.inner.has_tree_kernels()
    }
    fn launch_tree(&mut self, call: &TreeCall<'_>) -> std::result::Result<(), BackendError> {
        self.inner.launch_tree(call)
    }
    fn supports_v3(&self, op: V3Op) -> bool {
        self.inner.supports_v3(op)
    }
    fn launch_v3(&mut self, call: &V3Call<'_>) -> std::result::Result<(), BackendError> {
        self.inner.launch_v3(call)
    }
}

/// The handle of a [`TapBackend`]: what makes an engine on it a [`Trunk`].
pub struct Taps {
    slot: Slot,
    layers: [u16; 3],
}

/// `backend` with the capture of `layers` around it, and that of `streams` if there are files for it. The weights of
/// `store` are where the backend reads them.
pub fn tap(backend: Box<dyn Backend>, store: &dyn WeightStore, layers: [u16; 3], streams: Option<streams::Files>) -> Result<(TapBackend, Taps)> {
    let slot = Slot::default();
    let probe = Probe::of(store, layers)?;
    let streams = streams.map(|files| streams::Dump::of(files, store, layers[2], probe.d_model)).transpose()?;
    Ok((TapBackend { inner: backend, probe, slot: slot.clone(), mixer: Default::default(), logits: None, streams }, Taps { slot, layers }))
}

/// An engine on a [`TapBackend`]: it reads a sequence as a request without a past, and the backend hands its rows out.
pub struct Trunk {
    pub(super) engine: Arc<Engine>,
    taps: Taps,
}

impl Trunk {
    pub fn new(engine: Arc<Engine>, taps: Taps) -> Trunk {
        Trunk { engine, taps }
    }

    /// The rows of the sequence that `asked` reads, each to `emit`, until the request has ended.
    fn rows(&self, mut asked: Generation, rows: Receiver<std::result::Result<Row, String>>, wanted: usize, emit: &mut TapRowSink<'_>) -> io::Result<()> {
        let (mut seen, mut ended) = (0, false);
        let outcome = loop {
            match rows.recv_timeout(PATIENCE) {
                Ok(Ok(row)) => match emit(&row.taps, &row.logits) {
                    Ok(()) => seen += 1,
                    Err(e) => break Err(e),
                },
                Ok(Err(why)) => break Err(io::Error::other(why)),
                // The backend has let go of the sequence: it has all of its rows.
                Err(RecvTimeoutError::Disconnected) => break Ok(()),
                // What the engine launched for the request has run, and the rows of it are all here.
                Err(RecvTimeoutError::Timeout) if ended => break Ok(()),
                Err(RecvTimeoutError::Timeout) => match asked.events.try_recv() {
                    Ok(Event::Failed(e)) => break Err(io::Error::other(message_of(&e).to_string())),
                    Ok(Event::Finished { .. }) | Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => ended = true,
                    Ok(_) | Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
                },
            }
        };
        // Nothing waits for a row any more, so the engine is not held, and the request ends.
        drop(rows);
        self.taps.slot.lock().unwrap().take();
        let failed = std::iter::from_fn(|| asked.events.blocking_recv()).find_map(|e| match e {
            Event::Failed(e) => Some(io::Error::other(message_of(&e).to_string())),
            _ => None,
        });
        outcome?;
        match failed {
            Some(e) => Err(e),
            None if seen != wanted => Err(io::Error::other(format!("the engine read {seen} of {wanted} rows"))),
            None => Ok(()),
        }
    }
}

impl TapPrefillProvider for Trunk {
    fn prefill(&mut self, tokens: &[u32], layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        if layers != self.taps.layers {
            return Err(io::Error::other(format!("the capture is of layers {:?}, not of {layers:?}", self.taps.layers)));
        }
        let (rows, captured) = sync_channel(ROWS_AHEAD);
        *self.taps.slot.lock().unwrap() = Some(Job { left: tokens.len(), rows });
        // From its first row, whatever the engine has read before, and without drafts: the last row is a window of its
        // own, and the one token it answers with is thrown away.
        let request = GenerateRequest { k: Some(0), cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(tokens.to_vec(), 1) };
        match self.engine.submit(request) {
            Ok(asked) => self.rows(asked, captured, tokens.len(), emit),
            Err(refused) => {
                self.taps.slot.lock().unwrap().take();
                Err(io::Error::other(Fail::from(refused).message))
            }
        }
    }
}

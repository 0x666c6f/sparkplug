//! The step-graph glue on the device: `spk_sg_begin` / `spk_sg_end` (kernels/step_graph_ffi.cu)
//! against their CPU definition (src/step_graph/glue.rs, through `RefM2`), byte for byte on every
//! record they write, for every graph size B = 1, 2, 4, 8, 16, batches of 1 to 16 slots, draft
//! lengths L = 0 … 2 and K = 0 … 2; and the same two launches captured into a graph and replayed
//! with nothing written in between. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::arch::HeadMode;
use sparkplug_core::backend::{SpkSlotView, SpkStepCtl};
use sparkplug_cuda::step_graph::glue::{abi_layout, SpkSgRecord, SPK_NO_DRAFT};
use sparkplug_cuda::step_graph::{ffi, GraphKey, M2Backend, M2Call, RefM2, StepControl};
use sparkplug_cuda::CudaBackend;

const SLOTS: u32 = 16;
const RING: u32 = 64;

#[test]
fn the_kernel_compiler_lays_out_the_glue_records_like_the_rust_mirrors() {
    let rust: Vec<u64> =
        abi_layout().into_iter().flat_map(|(_, size, fields)| std::iter::once(size as u64).chain(fields.into_iter().map(|f| f.1 as u64))).collect();
    assert_eq!(ffi::c_layout(), rust);
}

/// A deterministic control block for batch entry `e` of slot `slot`.
fn ctl_of(e: u32, slot: u32) -> SpkStepCtl {
    let mut c = StepControl::fresh_ctl(slot);
    c.position = 1000 + 17 * e as u64;
    c.context_len = c.position;
    c.ring_base = e % 4;
    c.commit_row = e % 3;
    c.k_drafts = e % 3;
    c.rows = 1 + c.k_drafts;
    c.flags_in = 0x10 * e;
    c.window_ids = std::array::from_fn(|i| 100 * (e + 1) + i as u32);
    c
}

/// What the step body would have done to working entry `b` in step `step`: emit, move, propose.
fn body(c: &mut SpkStepCtl, b: u32, step: u32) {
    c.n_emit = 1 + (b + step) % 3;
    c.n_acc = c.n_emit - 1;
    for i in 0..c.n_emit as usize {
        c.emit_ids[i] = 5000 + 10 * b + i as u32 + 100 * step;
    }
    c.window_ids[0] = c.emit_ids[c.n_emit as usize - 1];
    c.position += c.n_emit as u64;
    c.context_len = c.position;
    c.commit_row = c.n_acc;
    c.ring_base = (c.ring_base + 1 + c.n_acc) % 4;
    c.active_routes = 6 + b;
    // A cut proposal on odd entries, a stop on every fifth step.
    c.next_drafts = [700 + b, if b % 2 == 0 { 701 + b } else { SPK_NO_DRAFT }, 702, 703, 704, 705, 706, 707];
    c.flags_out = if (b + step) % 5 == 4 { sparkplug_core::backend::CTL_STOP_HIT } else { 0 };
}

/// Everything the glue writes, with the one device address it stores (`ctl.batch`) cleared.
#[derive(Debug, PartialEq)]
struct Observed {
    records: Vec<SpkSgRecord>,
    work: Vec<Vec<u8>>,
    batch: Vec<Vec<u8>>,
    batch_flags: u32,
}

fn bytes_of(mut c: SpkStepCtl) -> Vec<u8> {
    c.batch = 0;
    c.to_bytes().to_vec()
}

/// `n` slots on the graph `key`, `steps` steps; eager launches with the step body done by the
/// host between `spk_sg_begin` and `spk_sg_end`.
fn eager<B: M2Backend>(be: &mut B, key: GraphKey, n: u32, steps: u32) -> Observed {
    let mut sc = StepControl::new(be.as_backend(), SLOTS, RING).unwrap();
    for s in 0..SLOTS {
        let view = SpkSlotView { ring: 0x10_0000 * (s as u64 + 1), ring_entries: 4, ..Default::default() };
        sc.write_slot_record(be.as_backend(), s, &view).unwrap();
    }
    let map = sc.map();
    let args = map.sg_args(&key);
    // Slot ids out of order, so batch entry and slot id differ.
    let slot_ids: Vec<u32> = (0..n).map(|e| (7 * e + 3) % SLOTS).collect();
    if key.is_batched() {
        sc.write_batch(be.as_backend(), &slot_ids, key.k, key.batch as u32).unwrap();
        for (e, &s) in slot_ids.iter().enumerate() {
            sc.write_batch_ctl(be.as_backend(), e as u32, &ctl_of(e as u32, s)).unwrap();
        }
    } else {
        sc.write_fast(be.as_backend(), &ctl_of(0, slot_ids[0])).unwrap();
    }
    let launches = n.div_ceil(key.batch as u32);
    let mut records = vec![];
    for step in 0..steps {
        for _ in 0..launches {
            if key.has_begin() {
                be.launch_m2(&M2Call::SgBegin(sparkplug_cuda::step_graph::SpkSgArgs { flags: 0, ..args })).unwrap();
            }
            for b in 0..key.batch as u32 {
                let at = map.ctl(b);
                let mut raw = [0u8; SpkStepCtl::BYTES];
                be.as_backend().read(at, &mut raw).unwrap();
                let mut c = SpkStepCtl::from_bytes(&raw);
                body(&mut c, b, step);
                be.as_backend().write(at, &c.to_bytes()).unwrap();
            }
            be.launch_m2(&M2Call::SgEnd(args)).unwrap();
        }
        records.extend(sc.poll(be.as_backend()).unwrap());
    }
    observe(be, &sc, records, key)
}

fn observe<B: M2Backend>(be: &mut B, sc: &StepControl, records: Vec<SpkSgRecord>, key: GraphKey) -> Observed {
    let map = sc.map();
    let work = (0..key.batch as u32)
        .map(|b| {
            let mut raw = [0u8; SpkStepCtl::BYTES];
            be.as_backend().read(map.ctl(b), &mut raw).unwrap();
            bytes_of(SpkStepCtl::from_bytes(&raw))
        })
        .collect();
    let batch = (0..SLOTS).map(|e| bytes_of(sc.read_batch_ctl(be.as_backend(), e).unwrap())).collect();
    let batch_flags = sc.read_batch(be.as_backend()).unwrap().flags;
    Observed { records, work, batch, batch_flags }
}

fn keys() -> Vec<GraphKey> {
    let mut keys = vec![];
    for verify in 0..=2u8 {
        for k in 0..=2u8 {
            keys.push(GraphKey::fast(k, verify, HeadMode::Full));
        }
        keys.push(GraphKey::batched(2, 2, verify, HeadMode::Full));
    }
    keys.push(GraphKey::batched(4, 0, 0, HeadMode::Full));
    keys.push(GraphKey::batched(8, 0, 0, HeadMode::Full));
    keys.push(GraphKey::batched(16, 1, 1, HeadMode::Full));
    keys
}

#[test]
fn begin_and_end_on_the_device_write_what_the_cpu_definition_writes() {
    let mut dev = CudaBackend::new().expect("CUDA backend");
    for key in keys() {
        let sizes: Vec<u32> = match key.batch {
            1 => vec![1],
            2 => vec![1, 2],
            4 => vec![3, 4],
            _ => vec![5, 8, 9, 11, 16],
        };
        for n in sizes {
            let want = eager(&mut RefM2::new(), key, n, 6);
            let got = eager(&mut dev, key, n, 6);
            assert_eq!(got.records.len(), want.records.len(), "{key:?} n = {n}: records");
            for (g, w) in got.records.iter().zip(&want.records) {
                assert_eq!(g, w, "{key:?} n = {n}: record {}", w.seq);
            }
            assert_eq!(got.work, want.work, "{key:?} n = {n}: working control blocks");
            assert_eq!(got.batch, want.batch, "{key:?} n = {n}: batch control blocks");
            assert_eq!(got.batch_flags, want.batch_flags, "{key:?} n = {n}: batch window");
        }
    }
}

/// `spk_sg_begin` + `spk_sg_end` captured once and replayed: the window moves on the device, so
/// 11 slots on the B = 8 graph are two replays with nothing written in between.
fn replayed<B: M2Backend>(be: &mut B, steps: u32) -> Observed {
    let key = GraphKey::batched(8, 0, 0, HeadMode::Full);
    let mut sc = StepControl::new(be.as_backend(), SLOTS, RING).unwrap();
    let slot_ids: Vec<u32> = (0..11).map(|e| (5 * e + 1) % SLOTS).collect();
    sc.write_batch(be.as_backend(), &slot_ids, 0, 8).unwrap();
    for (e, &s) in slot_ids.iter().enumerate() {
        sc.write_batch_ctl(be.as_backend(), e as u32, &ctl_of(e as u32, s)).unwrap();
    }
    let args = sc.map().sg_args(&key);
    be.as_backend().begin_graph().unwrap();
    be.launch_m2(&M2Call::SgBegin(sparkplug_cuda::step_graph::SpkSgArgs { flags: 0, ..args })).unwrap();
    be.launch_m2(&M2Call::SgEnd(args)).unwrap();
    let g = be.as_backend().end_graph().unwrap();
    let mut records = vec![];
    for _ in 0..steps {
        be.as_backend().run_graph(g).unwrap();
        be.as_backend().run_graph(g).unwrap();
        records.extend(sc.poll(be.as_backend()).unwrap());
    }
    observe(be, &sc, records, key)
}

#[test]
fn a_captured_glue_pair_replays_like_the_cpu_definition() {
    let mut dev = CudaBackend::new().expect("CUDA backend");
    let want = replayed(&mut RefM2::new(), 3);
    let got = replayed(&mut dev, 3);
    assert_eq!(want.records.len(), 33);
    assert_eq!(got, want);
    // The records of one step cover the 11 slots once each, in batch order.
    assert_eq!(got.records[..11].iter().map(|r| r.batch_index).collect::<Vec<_>>(), (0..11).collect::<Vec<_>>());
    assert_eq!(got.batch_flags, 0, "after the second window, the first again");
}

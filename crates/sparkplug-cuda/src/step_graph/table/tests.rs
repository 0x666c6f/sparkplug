//! The table on a toy model whose every step is real reference kernels.
//!
//! The model: 16 tokens, `next(t) = (5t + 3) mod 16`. Its trunk is K01 (embed the window) → K03
//! (logits, one row per window token) → K14 (sample, verify); the head matrix puts 1.0 at
//! `[next(t), t]`, so row `r` samples `next(window[r])`. Its drafter repeats K01 → K13 with its
//! own head — the same function, or a deliberately wrong one — and writes each proposal through
//! a shortlist that can cut it. Whatever the drafter does, the emitted tokens must be the
//! sequence `t, next(t), next(next(t)), …`: MTP changes how many tokens a step emits, never which.
use std::cell::Cell;
use std::mem::offset_of;

use sparkplug_core::arch::{HeadMode, StepPart};
use sparkplug_core::backend::*;
use sparkplug_core::engine::Precapture;
use sparkplug_core::error::{ArchError, BackendError};
use sparkplug_core::sampler::verify_commit;
use sparkplug_core::weights::TensorFormat;

use super::*;
use crate::levers::Levers;
use crate::step_graph::control::StepControl;
use crate::step_graph::glue::{SpkSgRecord, SPK_NO_DRAFT};
use crate::step_graph::key::graph_batch;
use crate::step_graph::reference::RefM2;

const V: u32 = 16;
const ONE: u16 = 0x3F80; // 1.0 in BF16

fn next(t: u32) -> u32 {
    (5 * t + 3) % V
}

/// `n` tokens of the model's sequence after `start`.
fn stream(start: u32, n: usize) -> Vec<u32> {
    std::iter::successors(Some(next(start)), |&t| Some(next(t))).take(n).collect()
}

struct EntryBufs {
    plain: Dev,
    logits: Dev,
    sampled: Dev,
    dplain: Dev,
    dlogits: Dev,
    raw: Dev,
}

struct Toy {
    table: SpkWeight,
    head: SpkWeight,
    dhead: SpkWeight,
    shortlist: Dev,
    bufs: Vec<EntryBufs>,
    scratch: Dev,
    /// Makes the program do something no capture allows (a host write) before it launches.
    host_write: Cell<bool>,
    /// The largest K the program has a drafter for.
    max_k: u8,
}

fn matrix(be: &mut dyn Backend, at: impl Fn(u32, u32) -> bool) -> SpkWeight {
    let bytes: Vec<u8> = (0..V).flat_map(|r| (0..V).map(move |c| (r, c))).flat_map(|(r, c)| (if at(r, c) { ONE } else { 0 }).to_le_bytes()).collect();
    let buf = be.alloc(bytes.len() as u64, MemClass::Scratch).unwrap();
    be.write(buf.dev, &bytes).unwrap();
    SpkWeight { dev: buf.dev, bytes: buf.bytes, format: TensorFormat::RawBf16 as u32, n: V, k: V, ..Default::default() }
}

impl Toy {
    /// `dnext`: what the drafter believes follows a token; `cut`: what the shortlist turns a
    /// proposal into (`SPK_NO_DRAFT` cuts the draft there).
    fn new(be: &mut dyn Backend, dnext: impl Fn(u32) -> u32, cut: impl Fn(u32) -> u32) -> Toy {
        let table = matrix(be, |r, c| r == c);
        let head = matrix(be, |v, t| v == next(t));
        let dhead = matrix(be, |v, t| v == dnext(t));
        let shortlist = be.alloc(V as u64 * 4, MemClass::Scratch).unwrap().dev;
        be.write(shortlist, &(0..V).flat_map(|v| cut(v).to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let mut alloc = |bytes: u64| be.alloc(bytes, MemClass::Scratch).unwrap().dev;
        let bufs = (0..8)
            .map(|_| EntryBufs {
                plain: alloc(8 * V as u64 * 2),
                logits: alloc(8 * V as u64 * 4),
                sampled: alloc(8 * 4),
                dplain: alloc(V as u64 * 2),
                dlogits: alloc(V as u64 * 4),
                raw: alloc(8 * 4),
            })
            .collect();
        let scratch = alloc(8);
        Toy { table, head, dhead, shortlist, bufs, scratch, host_write: Cell::new(false), max_k: 7 }
    }

    fn perfect(be: &mut dyn Backend) -> Toy {
        Toy::new(be, next, |v| v)
    }

    fn trunk(&self, key: &GraphKey, ctl: Dev, b: &EntryBufs, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let rows = key.rows();
        let embed = SpkEmbedGatherArgs { ctl, ids: 0, table: self.table, streams: 0, plain: b.plain, rows, d_model: V, ..Default::default() };
        sink.launch(&KernelCall::EmbedGather(&embed))?;
        let head = SpkLinearArgs { w: self.head, x: b.plain, y: b.logits, epilogue: SPK_EPI_F32, rows, ..Default::default() };
        sink.launch(&KernelCall::LinearDecode(&head))?;
        Ok(())
    }

    fn sample(&self, key: &GraphKey, ctl: Dev, b: &EntryBufs, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let a = SpkSampleArgs {
            ctl,
            logits: b.logits,
            sampled: b.sampled,
            ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
            rows: key.rows(),
            vocab: V,
            ring_entries: 4,
            ..Default::default()
        };
        sink.launch(&KernelCall::SampleVerify(&a))?;
        Ok(())
    }

    /// Draft `i` continues the token the step committed (i = 0) or the previous raw proposal.
    fn drafter(&self, key: &GraphKey, ctl: Dev, b: &EntryBufs, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let drafts = ctl + offset_of!(SpkStepCtl, next_drafts) as u64;
        for i in 0..key.k as u64 {
            let ids = if i == 0 { 0 } else { b.raw + 4 * (i - 1) };
            let embed = SpkEmbedGatherArgs { ctl, ids, table: self.table, streams: 0, plain: b.dplain, rows: 1, d_model: V, ..Default::default() };
            sink.launch(&KernelCall::EmbedGather(&embed))?;
            let head = SpkHeadArgs { head: self.dhead, x: b.dplain, logits: b.dlogits, ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, rows: 1, ..Default::default() };
            sink.launch(&KernelCall::HeadScreen(&SpkHeadArgs { argmax_out: b.raw + 4 * i, ..head }))?;
            sink.launch(&KernelCall::HeadScreen(&SpkHeadArgs { argmax_out: drafts + 4 * i, shortlist: self.shortlist, ..head }))?;
        }
        Ok(())
    }
}

impl StepEmitter for Toy {
    fn emit(&self, key: &GraphKey, map: &ControlMap, sink: &mut dyn Backend) -> Result<(), ArchError> {
        if key.k > self.max_k {
            return Err(ArchError::Unsupported(format!("K = {} (this program drafts at most {})", key.k, self.max_k)));
        }
        if self.host_write.get() {
            sink.write(self.scratch, &[1])?;
        }
        for (e, b) in self.bufs.iter().enumerate().take(key.batch as usize) {
            let ctl = map.ctl(e as u32);
            if key.part != StepPart::DraftOnly {
                self.trunk(key, ctl, b, sink)?;
            }
            if key.part == StepPart::Whole {
                self.sample(key, ctl, b, sink)?;
            }
            if key.part != StepPart::TargetOnly {
                self.drafter(key, ctl, b, sink)?;
            }
        }
        Ok(())
    }
}

/// Per step, `(L, n_acc, n_emit)` of slot 0.
type Trace = Vec<(u32, u32, u32)>;

struct Rig {
    be: RefM2,
    control: StepControl,
    toy: Toy,
    graphs: StepGraphs,
}

fn rig(policy: GraphPolicy, slots: u32, make: impl FnOnce(&mut dyn Backend) -> Toy) -> Rig {
    let mut be = RefM2::new();
    let control = StepControl::new(&mut be, slots, 256).unwrap();
    let toy = make(&mut be);
    let graphs = StepGraphs::new(policy, control.map());
    Rig { be, control, toy, graphs }
}

impl Rig {
    /// Starts `starts.len()` slots, slot `s` on token `starts[s]`: the fast path for one slot,
    /// batch entries otherwise.
    fn start(&mut self, starts: &[u32]) {
        let slots: Vec<u32> = (0..starts.len() as u32).collect();
        for (&s, &t) in slots.iter().zip(starts) {
            let mut c = StepControl::fresh_ctl(s);
            c.window_ids[0] = t;
            if starts.len() == 1 {
                self.control.write_fast(&mut self.be, &c).unwrap();
            } else {
                self.control.write_batch_ctl(&mut self.be, s, &c).unwrap();
            }
        }
        if starts.len() > 1 {
            let k = self.graphs.policy().k_for_batch(starts.len() as u32);
            self.control.write_batch(&mut self.be, &slots, k, graph_batch(starts.len().min(8) as u32)).unwrap();
        }
    }

    /// One step of a batch whose slots hold `drafts` drafts; returns its records.
    fn step(&mut self, drafts: &[u32]) -> Vec<SpkSgRecord> {
        let plan = self.graphs.policy().plan(drafts.len() as u32, drafts);
        self.graphs.step(&mut self.be, &self.toy, &plan).unwrap();
        self.control.poll(&mut self.be).unwrap()
    }

    /// Steps until every slot has emitted `n` tokens; returns the tokens per slot and, per step,
    /// `(L, n_acc, n_emit)` of slot 0.
    fn decode(&mut self, slots: usize, n: usize) -> (Vec<Vec<u32>>, Trace) {
        let mut out = vec![vec![]; slots];
        let mut drafts = vec![0u32; slots];
        let mut trace = vec![];
        while out.iter().any(|o| o.len() < n) {
            let verify = self.graphs.policy().plan(slots as u32, &drafts)[0].key.verify as u32;
            let recs = self.step(&drafts);
            assert_eq!(recs.len(), slots, "one record per live slot");
            for r in &recs {
                let s = r.slot_id as usize;
                out[s].extend_from_slice(r.emitted());
                drafts[s] = r.next_drafts();
                assert_eq!(r.flags_out, 0);
            }
            trace.push((verify, recs[0].n_acc, recs[0].n_emit));
        }
        (out, trace)
    }
}

fn mtp(max_concurrency: u32) -> GraphPolicy {
    GraphPolicy { max_concurrency, ..Default::default() }
}

#[test]
fn start_up_captures_the_policys_graphs_default_first() {
    let mut r = rig(mtp(8), 4, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    let keys = r.graphs.keys();
    assert_eq!(keys.len(), 7);
    assert!(keys.iter().all(|k| matches!(r.graphs.state(k), Some(GraphState::Captured(_)))));
    assert_eq!(r.graphs.state(&r.graphs.policy().default_key()), Some(&GraphState::Captured(GraphId(0))), "the default graph is captured first");
    assert_eq!(r.graphs.stats(), GraphStats { captured: 7, ..Default::default() });
    assert!(r.graphs.take_warnings().is_empty());
    assert_eq!(r.be.executed(), 0, "capturing runs nothing");
    // A batched graph is begin, the program of each entry, end; the fast path only ends.
    let names = |r: &Rig, key: &GraphKey| {
        let Some(GraphState::Captured(id)) = r.graphs.state(key) else { panic!("{key} is not captured") };
        r.be.graph(*id).unwrap().iter().map(|l| l.name()).collect::<Vec<_>>()
    };
    assert_eq!(
        names(&r, &GraphKey::batched(4, 1, 1, HeadMode::Screen)),
        [&["spk_sg_begin"][..], &["K01", "K03", "K14", "K01", "K13", "K13"].repeat(4), &["spk_sg_end"]].concat()
    );
    assert_eq!(names(&r, &GraphKey::fast(2, 1, HeadMode::Screen)), ["K01", "K03", "K14", "K01", "K13", "K13", "K01", "K13", "K13", "spk_sg_end"]);
    // Starting up twice captures nothing twice.
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    assert_eq!(r.graphs.stats().captured, 7);
}

#[test]
fn the_fast_path_emits_the_models_sequence_and_follows_the_draft_length() {
    let mut r = rig(mtp(1), 1, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    r.start(&[4]);
    let (out, trace) = r.decode(1, 40);
    assert_eq!(out[0][..40], stream(4, 40)[..]);
    // After prefill the window holds no draft (L = 0, one token); then every step verifies two
    // drafts of a perfect drafter and emits three tokens.
    assert_eq!(trace[0], (0, 0, 1));
    assert!(trace[1..].iter().all(|&t| t == (2, 2, 3)), "{trace:?}");
    let stats = r.graphs.stats();
    assert_eq!((stats.replays as usize, stats.eager_runs), (trace.len(), 0));
    assert_eq!(r.control.read_fast(&mut r.be).unwrap().position, out[0].len() as u64);
}

#[test]
fn wrong_drafts_are_rejected_and_cut_drafts_shorten_the_next_step() {
    // The drafter is wrong about what follows token 7 and cuts every proposal of token 5.
    let dnext = |t: u32| if t == 7 { (next(t) + 1) % V } else { next(t) };
    let cut = |v: u32| if v == 5 { SPK_NO_DRAFT } else { v };
    let mut r = rig(mtp(1), 1, |be| Toy::new(be, dnext, cut));
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    r.start(&[0]);
    let (out, trace) = r.decode(1, 64);
    assert_eq!(out[0][..64], stream(0, 64)[..], "MTP never changes the emitted tokens");
    let lengths: Vec<u32> = trace.iter().map(|t| t.0).collect();
    for l in 0..=2 {
        assert!(lengths.contains(&l), "no step verified {l} drafts: {lengths:?}");
    }
    assert!(trace.iter().any(|&(l, acc, _)| acc < l), "no draft was ever rejected: {trace:?}");
    assert!(trace.iter().all(|&(l, acc, emit)| acc <= l && emit == acc + 1));
    // Every draft length ran its own captured graph.
    assert_eq!(r.graphs.stats().eager_runs, 0);
    assert_eq!(r.graphs.keys().len(), 3);
}

#[test]
fn a_shape_is_captured_on_first_use() {
    let policy = GraphPolicy { precapture: Precapture::None, ..mtp(1) };
    let mut r = rig(policy, 1, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    assert!(r.graphs.keys().is_empty());
    r.start(&[2]);
    let (out, _) = r.decode(1, 10);
    assert_eq!(out[0][..10], stream(2, 10)[..]);
    assert_eq!(r.graphs.stats().captured, 2, "L = 0 and L = 2");
}

#[test]
fn a_failed_capture_runs_eagerly_with_the_same_results() {
    let run = |host_write: bool| {
        let policy = GraphPolicy { allow_eager: true, ..mtp(1) };
        let dnext = |t: u32| if t % 5 == 0 { 1 } else { next(t) };
        let mut r = rig(policy, 1, |be| Toy::new(be, dnext, |v| if v == 12 { SPK_NO_DRAFT } else { v }));
        r.toy.host_write.set(host_write);
        r.graphs.startup(&mut r.be, &r.toy).unwrap();
        r.start(&[3]);
        let (out, trace) = r.decode(1, 48);
        (out, trace, r.graphs.stats(), r.graphs.take_warnings(), r.graphs.keys().iter().map(|k| r.graphs.state(k).cloned().unwrap()).collect::<Vec<_>>())
    };
    let (graph_out, graph_trace, graph_stats, graph_warnings, _) = run(false);
    let (eager_out, eager_trace, eager_stats, eager_warnings, states) = run(true);
    assert_eq!(graph_out[0][..48], stream(3, 48)[..]);
    assert_eq!((&eager_out, &eager_trace), (&graph_out, &graph_trace));
    assert!(graph_warnings.is_empty() && graph_stats.eager_runs == 0);
    assert_eq!((eager_stats.captured, eager_stats.capture_failures, eager_stats.replays), (0, 3, 0));
    assert_eq!(eager_stats.eager_runs, graph_stats.replays);
    assert_eq!(eager_warnings.len(), 3);
    assert!(eager_warnings[0].contains("runs eagerly"), "{eager_warnings:?}");
    assert!(states.iter().all(|s| matches!(s, GraphState::Eager { reason } if reason.contains("host writes"))));
}

#[test]
fn unwinding_the_emitter_discards_the_capture_before_retry() {
    let mut r = rig(mtp(1), 1, Toy::perfect);
    let key = r.graphs.policy().default_key();
    let interrupted = |_: &GraphKey, _: &ControlMap, sink: &mut dyn Backend| -> Result<(), ArchError> {
        sink.fork()?;
        sink.lane(true)?;
        panic!("interrupted emission");
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r.graphs.capture(&mut r.be, &interrupted, key).unwrap();
    }));
    assert!(result.is_err());
    r.be.sync().unwrap();
    assert!(matches!(r.graphs.capture(&mut r.be, &r.toy, key), Ok(GraphState::Captured(GraphId(0)))));
}

#[test]
fn the_default_graph_must_capture_unless_eager_is_allowed() {
    let mut r = rig(mtp(1), 1, Toy::perfect);
    r.toy.host_write.set(true);
    let err = r.graphs.startup(&mut r.be, &r.toy).unwrap_err();
    assert!(matches!(&err, GraphError::DefaultCapture { key, .. } if *key == r.graphs.policy().default_key()), "{err}");
    assert!(err.to_string().contains("--allow-eager"));
    // The failed capture left the backend usable without retaining a partial graph.
    assert!(r.be.graph(GraphId(0)).is_none());
    r.toy.host_write.set(false);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    assert_eq!(r.graphs.stats().captured, 3);
}

#[test]
fn a_shape_without_a_program_is_unavailable() {
    // A program without a drafter, as M1's: the MTP policy has nothing to step with …
    let mut r = rig(mtp(8), 4, Toy::perfect);
    r.toy.max_k = 0;
    let err = r.graphs.startup(&mut r.be, &r.toy).unwrap_err();
    assert!(matches!(err, GraphError::Unavailable { .. }), "{err}");
    // … and the exact-decode policy captures its four graphs.
    let mut r = rig(GraphPolicy::exact_decode(8), 4, Toy::perfect);
    r.toy.max_k = 0;
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    assert_eq!(r.graphs.stats().captured, 4);
    // A shape outside the policy is recorded as unavailable, with a warning, and cannot run.
    let key = GraphKey::fast(2, 0, HeadMode::Full);
    assert!(matches!(r.graphs.capture(&mut r.be, &r.toy, key), Ok(GraphState::Unavailable { .. })));
    assert_eq!(r.graphs.take_warnings().len(), 1);
    assert!(matches!(r.graphs.run(&mut r.be, &r.toy, key), Err(GraphError::Unavailable { .. })));
    assert!(matches!(r.graphs.run(&mut r.be, &r.toy, GraphKey::batched(3, 0, 0, HeadMode::Full)), Err(GraphError::Key(_))));
}

#[test]
fn a_batch_pads_to_the_next_graph_size_and_padding_leaves_no_trace() {
    let mut r = rig(mtp(8), 3, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    r.start(&[1, 6, 11]);
    let (out, _) = r.decode(3, 12);
    for (s, start) in [1, 6, 11].into_iter().enumerate() {
        assert_eq!(out[s][..12], stream(start, 12)[..], "slot {s}");
    }
    // Three slots ran the B = 4 graph, K = 2: one token each in the first step, three in the four
    // after it, and one record per slot and step.
    let key = GraphKey::batched(4, 2, 2, HeadMode::Screen);
    assert_eq!((r.graphs.stats().replays, r.control.read_seq()), (5, 15));
    assert!(matches!(r.graphs.state(&key), Some(GraphState::Captured(_))));
    // The padding entry ran on a copy of entry 0's records and was dropped: the batch's fourth
    // block was never written.
    assert_eq!(r.be.mem().read(r.control.batch_ctl(3), 512).unwrap(), vec![0u8; 512]);
    assert_eq!(r.control.read_batch(&mut r.be).unwrap().flags, 0, "the window is back at entry 0");
}

#[test]
fn two_slots_keep_mtp_and_verify_the_longest_draft() {
    // Slot 1's drafter proposals of token 9 are cut, so the two windows differ in length and
    // the shorter one is padded with a guess.
    let cut = |v: u32| if v == 9 { SPK_NO_DRAFT } else { v };
    let mut r = rig(mtp(2), 2, |be| Toy::new(be, next, cut));
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    r.start(&[0, 5]);
    let (out, _) = r.decode(2, 40);
    assert_eq!(out[0][..40], stream(0, 40)[..]);
    assert_eq!(out[1][..40], stream(5, 40)[..]);
    let lengths: Vec<u8> = r.graphs.keys().iter().filter(|k| k.batch == 2).map(|k| k.verify).collect();
    assert!(lengths.contains(&2) && lengths.len() >= 2, "B = 2 ran at draft lengths {lengths:?}");
    assert_eq!(r.graphs.stats().eager_runs, 0);
}

#[test]
fn more_than_eight_slots_run_as_two_launches() {
    let mut r = rig(mtp(16), 11, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    let starts: Vec<u32> = (0..11).map(|s| (3 * s + 1) % V).collect();
    r.start(&starts);
    let plan = r.graphs.policy().plan(11, &[]);
    assert_eq!(plan.iter().map(|l| (l.key.batch, l.first, l.live)).collect::<Vec<_>>(), [(8, 0, 8), (4, 8, 3)]);
    let (out, _) = r.decode(11, 6);
    for (s, &start) in starts.iter().enumerate() {
        assert_eq!(out[s][..6], stream(start, 6)[..], "slot {s}");
    }
    // One draft each: 1 + 2 + 2 + 2 tokens in 4 steps × (the B = 8 graph, then the B = 4 graph on
    // the last three slots).
    assert_eq!((r.graphs.stats().replays, r.control.read_seq()), (8, 44));
    assert_eq!(r.control.read_batch(&mut r.be).unwrap().flags, 0);
}

#[test]
fn host_sampler_steps_run_as_two_graphs_with_the_host_in_between() {
    for slots in [1usize, 2] {
        let policy = GraphPolicy { head: HeadMode::Full, ..mtp(2) };
        let mut r = rig(policy, 2, Toy::perfect);
        let starts = [2u32, 13];
        r.start(&starts[..slots]);
        let mut out = vec![vec![]; slots];
        let mut drafts = vec![0u32; slots];
        for _ in 0..10 {
            let key = r.graphs.policy().plan(slots as u32, &drafts)[0].key;
            assert_eq!(r.graphs.run(&mut r.be, &r.toy, key.with_part(StepPart::TargetOnly)).map(|ran| matches!(ran, Ran::Graph(_))), Ok(true));
            assert!(r.control.poll(&mut r.be).unwrap().is_empty(), "TargetOnly publishes nothing");
            // The host samples each row and commits, writing what K14 would.
            for e in 0..slots as u32 {
                let mut ctl = if slots == 1 { r.control.read_fast(&mut r.be).unwrap() } else { r.control.read_batch_ctl(&mut r.be, e).unwrap() };
                let rows = 1 + ctl.k_drafts as usize;
                assert_eq!(rows as u32, key.rows());
                let logits = r.be.mem().f32s(r.toy.bufs[e as usize].logits, rows * V as usize).unwrap();
                let sampled: Vec<u32> = logits.chunks(V as usize).map(|row| row.iter().position(|&l| l == 1.0).unwrap() as u32).collect();
                verify_commit(&mut ctl, &sampled, 4);
                if slots == 1 {
                    r.control.write_fast(&mut r.be, &ctl).unwrap();
                } else {
                    r.control.write_batch_ctl(&mut r.be, e, &ctl).unwrap();
                }
            }
            r.graphs.run(&mut r.be, &r.toy, key.with_part(StepPart::DraftOnly)).unwrap();
            let recs = r.control.poll(&mut r.be).unwrap();
            assert_eq!(recs.len(), slots);
            for rec in recs {
                out[rec.slot_id as usize].extend_from_slice(rec.emitted());
                drafts[rec.slot_id as usize] = rec.next_drafts();
            }
        }
        for s in 0..slots {
            let n = out[s].len();
            assert!(n >= 20, "slot {s} emitted {n} tokens in 10 steps");
            assert_eq!(out[s], stream(starts[s], n), "{slots} slots, slot {s}");
        }
    }
}

#[test]
fn levers_reach_the_launch_list_through_the_table() {
    // The toy program has nothing L4 fuses and no GDP mixer: the list is unchanged, and the
    // table reports what the sink saw.
    let policy = GraphPolicy { levers: Levers::ALL, ..mtp(1) };
    let mut r = rig(policy, 1, Toy::perfect);
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
    let stats = r.graphs.sink_stats(&r.graphs.policy().default_key()).unwrap();
    assert_eq!((stats.emitted, stats.launched, stats.fused_away()), (9, 9, 0));
    r.start(&[4]);
    assert_eq!(r.decode(1, 9).0[0][..9], stream(4, 9)[..]);
}

#[test]
fn an_error_of_the_program_is_not_mistaken_for_a_capture_failure() {
    struct Broken;
    impl StepEmitter for Broken {
        fn emit(&self, _: &GraphKey, _: &ControlMap, _: &mut dyn Backend) -> Result<(), ArchError> {
            Err(ArchError::Backend(BackendError::Invalid("bad pointer".into())))
        }
    }
    let mut r = rig(mtp(1), 1, Toy::perfect);
    let err = r.graphs.startup(&mut r.be, &Broken).unwrap_err();
    assert_eq!(err, GraphError::Arch(ArchError::Backend(BackendError::Invalid("bad pointer".into()))));
    // The capture was closed: the next one starts cleanly.
    r.graphs.startup(&mut r.be, &r.toy).unwrap();
}

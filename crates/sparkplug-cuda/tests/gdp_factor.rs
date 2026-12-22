//! K09 under factor commit (`SPK_GDP_FACTOR_COMMIT`, lever L3) on the device at NemoChonk-Nano's
//! mixer geometry (24 heads, key 128, value 64, three Householder updates, d_model 3072), in the
//! ring of four entries the engine allocates for K = 2 and in that of nine for windows of eight
//! rows: a slot stepped with the flag produces, bit for bit, the outputs of the device K09 on a
//! full-state ring and the states it stored wherever a state is stored in full; both meet the
//! reference within the K09 tolerances of tests/gdp.rs.
//! Also: what a draft row writes, and what is unsupported. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkGdpDecodeArgs, SpkSlotView, SpkStepCtl, SPK_GDP_FACTOR_COMMIT};
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::Rng;

const G: GdpGeom = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
const D: usize = 3072;
/// The ring of K = 2, whose windows have at most three rows.
const ENTRIES: u32 = 4;
/// Rows the buffers hold: those of the longest window.
const BUF_ROWS: usize = 8;
const NUMERIC_FAULT: u32 = 4;

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len() as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, n: u64) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n as usize];
    b.read(at, &mut v).unwrap();
    v
}

/// Deterministic BF16 values (as tests/gdp.rs makes them), `off` selecting the stream.
fn gen(n: usize, off: usize, s: f32, bias: f32) -> Vec<f32> {
    let f = |i: usize| ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0 * s - s / 2.0;
    bf16_slice_to_f32(&f32_to_bf16_bytes(&(0..n).map(|i| bias + f(i + off)).collect::<Vec<_>>()))
}

fn width() -> usize {
    (G.conv_channels() + G.o_dim()) as usize
}

/// The position of the first row of the first step. The checkpoint grid (64) is crossed often.
const START: u64 = 60;

/// One copy of a slot: its ring (the mixer is the second of two in an entry, so ring_offset is
/// not 0), control block, slot record, output and records scratch.
#[derive(Clone, Copy)]
struct Side {
    a: SpkGdpDecodeArgs,
    ring: Dev,
    ctl: Dev,
}

/// Slot copies on one backend with the same weights, start state and inputs.
struct Rig<B> {
    b: B,
    sides: Vec<Side>,
    entries: u32,
    entry_bytes: u64,
}

impl<B: Backend> Rig<B> {
    fn new(mut b: B, sides: usize, entries: u32) -> Rig<B> {
        let g = G;
        let h = g.heads as usize;
        let bf = |b: &mut B, v: &[f32]| put(b, &f32_to_bf16_bytes(v), MemClass::Scratch);
        let decay_beta = bf(&mut b, &gen((h + h * g.householder as usize) * D, 3, 0.1, 0.0));
        let conv = bf(&mut b, &gen(g.conv_channels() as usize * 4, 5, 1.0, 0.0));
        let decay_params = bf(&mut b, &gen(2 * h, 11, 1.0, 0.0));
        let o_norm_weight = bf(&mut b, &gen(g.o_dim() as usize, 0, 0.2, 1.0));
        let u = put(&mut b, &vec![0u8; BUF_ROWS * width() * 2], MemClass::Scratch);
        let x = put(&mut b, &vec![0u8; BUF_ROWS * D * 2], MemClass::Scratch);
        let (ring_offset, entry_bytes) = (g.state_bytes(), 2 * g.state_bytes());
        // Entry 1 holds the start state; the other entries hold bytes no step may read.
        let mut ring_bytes: Vec<u8> = (0..entries as u64 * entry_bytes).map(|i| (i * 31 % 251) as u8).collect();
        let s0: Vec<u8> =
            (0..(g.recurrent_bytes() / 4) as usize).flat_map(|i| (((i + 13) * 2654435761 % 1000) as f32 / 1000.0 * 0.2 - 0.1).to_le_bytes()).collect();
        let w0 = f32_to_bf16_bytes(&gen(g.conv_channels() as usize * 3, 17, 2.0, 0.0));
        let at = (entry_bytes + ring_offset) as usize;
        ring_bytes[at..at + s0.len()].copy_from_slice(&s0);
        ring_bytes[at + s0.len()..at + s0.len() + w0.len()].copy_from_slice(&w0);
        let sides = (0..sides)
            .map(|_| {
                let ring = put(&mut b, &ring_bytes, MemClass::State);
                let sv = SpkSlotView { ring, ring_entries: entries, recurrent_bytes: entry_bytes, ..Default::default() };
                let slot = put(&mut b, &sv.to_bytes(), MemClass::Control);
                let ctl = put(&mut b, &SpkStepCtl { position: START, ring_base: 1, rows: 1, ..Default::default() }.to_bytes(), MemClass::Control);
                let out = put(&mut b, &vec![0u8; BUF_ROWS * g.o_dim() as usize * 2], MemClass::Scratch);
                let records = put(&mut b, &vec![0u8; BUF_ROWS * g.record_bytes() as usize], MemClass::Scratch);
                let a = SpkGdpDecodeArgs {
                    u,
                    x,
                    out,
                    decay_beta,
                    conv,
                    decay_params,
                    o_norm_weight,
                    ctl,
                    slot,
                    ring_offset,
                    rows: 1,
                    heads: g.heads,
                    key_dim: g.key_dim,
                    value_dim: g.value_dim,
                    householder: g.householder,
                    d_model: D as u32,
                    records,
                    ..Default::default()
                };
                Side { a, ring, ctl }
            })
            .collect();
        Rig { b, sides, entries, entry_bytes }
    }

    /// The inputs of step `n`, `rows` rows.
    fn inputs(&mut self, n: usize, rows: usize) {
        let a = self.sides[0].a;
        let u = gen(rows * width(), 101 * n, 2.0, 0.0);
        let x = gen(rows * D, 7 + 101 * n, 1.0, 0.0);
        self.b.write(a.u, &f32_to_bf16_bytes(&u)).unwrap();
        self.b.write(a.x, &f32_to_bf16_bytes(&x)).unwrap();
    }

    /// One decode step of `rows` rows on a side: plain K09, or the factor decode; its outputs.
    fn decode(&mut self, side: usize, rows: u32, factor: bool) -> Vec<u8> {
        let a = SpkGdpDecodeArgs { rows, flags: if factor { SPK_GDP_FACTOR_COMMIT } else { 0 }, ..self.sides[side].a };
        self.b.launch(&KernelCall::GdpDecode(&a)).unwrap();
        read(&mut self.b, a.out, rows as u64 * G.o_dim() as u64 * 2)
    }

    fn ctl(&mut self, side: usize) -> SpkStepCtl {
        SpkStepCtl::from_bytes(&read(&mut self.b, self.sides[side].ctl, SpkStepCtl::BYTES as u64))
    }

    fn set_ctl(&mut self, side: usize, c: &SpkStepCtl) {
        self.b.write(self.sides[side].ctl, &c.to_bytes()).unwrap();
    }

    /// What K14 does to the state fields of every side's control block when row `commit` commits.
    fn commit(&mut self, commit: u32) {
        for side in 0..self.sides.len() {
            let mut c = self.ctl(side);
            c.prev_ring_base = c.ring_base;
            c.ring_base = (c.ring_base + 1 + commit) % self.entries;
            c.commit_row = commit;
            c.position += 1 + commit as u64;
            self.set_ctl(side, &c);
        }
    }

    /// The mixer's record `[S | conv]` in entry `entry` of a side's ring.
    fn record(&mut self, side: usize, entry: u32) -> Vec<u8> {
        let at = self.sides[side].ring + entry as u64 * self.entry_bytes + self.sides[side].a.ring_offset;
        read(&mut self.b, at, G.state_bytes())
    }

    fn ring(&mut self, side: usize) -> Vec<u8> {
        read(&mut self.b, self.sides[side].ring, self.entries as u64 * self.entry_bytes)
    }
}

/// Largest distance, in BF16 steps, between two stored BF16 buffers, ignoring values that are
/// cancellation noise against the output scale (tests/gdp.rs `meets_the_reference`).
fn bf16_steps(got: &[u8], want: &[u8]) -> u32 {
    let ord = |c: &[u8]| {
        let v = u16::from_le_bytes([c[0], c[1]]);
        if v & 0x8000 != 0 {
            -((v & 0x7FFF) as i32)
        } else {
            v as i32
        }
    };
    let w = bf16_slice_to_f32(want);
    let rms = (w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
    got.chunks_exact(2)
        .zip(want.chunks_exact(2))
        .zip(&w)
        .filter(|t| t.1.abs() as f64 > 1e-4 * rms)
        .map(|((x, y), _)| (ord(x) - ord(y)).unsigned_abs())
        .max()
        .unwrap_or(0)
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    let (mut d2, mut w2) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite() && w.is_finite());
        d2 += (g as f64 - w as f64).powi(2);
        w2 += (w as f64).powi(2);
    }
    assert!(w2 > 0.0);
    (d2 / w2).sqrt()
}

/// A mixer record against the oracle's: state `rel ≤ 1e-4`, conv window exact.
fn state_meets_the_reference(what: &str, got: &[u8], want: &[u8]) {
    let n = G.recurrent_bytes() as usize;
    let r = rel(&f32_slice(&got[..n]), &f32_slice(&want[..n]));
    assert!(r <= 1e-4, "{what}: state rel {r:.3e}");
    assert!(got[n..] == want[n..], "{what}: conv windows are raw inputs: exact");
}

const K09: usize = 0;
const FACTOR: usize = 1;

#[test]
fn a_slot_under_factor_commit_decodes_what_k09_does_on_full_states_bit_for_bit() {
    // Windows of up to three rows; the reference is slow and follows the first steps.
    decodes_what_k09_does_on_full_states(ENTRIES, 160, 40);
}

#[test]
fn a_slot_with_windows_of_up_to_eight_rows_decodes_what_k09_does_on_full_states() {
    decodes_what_k09_does_on_full_states(9, 200, 12);
}

/// Steps of 1 to `entries − 1` rows, each committing any of them; the reference follows the first
/// `followed`.
fn decodes_what_k09_does_on_full_states(entries: u32, steps: usize, followed: usize) {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2, entries);
    let mut oracle = Rig::new(ReferenceBackend::new(), 1, entries);
    let mut rng = Rng::new(7);
    // Steps by the number of factor records their start state took, and drafts stored in full.
    let (mut chains, mut full_drafts) = (vec![0u32; entries as usize - 1], 0);
    let mut worst = (0u32, 0f64);
    for step in 0..steps {
        let rows = 1 + (rng.next_u64() % (entries as u64 - 1)) as u32;
        let ctl = dev.ctl(FACTOR);
        chains[ctl.factor_chain() as usize] += 1;
        dev.inputs(step, rows as usize);
        let want = dev.decode(K09, rows, false);
        let got = dev.decode(FACTOR, rows, true);
        assert!(got == want, "step {step}: outputs of {rows} rows differ from K09 on full states");
        let with_oracle = step < followed;
        if with_oracle {
            oracle.inputs(step, rows as usize);
            let reference = oracle.decode(0, rows, true);
            let (steps, r) = (bf16_steps(&got, &reference), rel(&bf16_slice_to_f32(&got), &bf16_slice_to_f32(&reference)));
            assert!(steps <= 1 && r <= 1e-4, "step {step}: outputs against the reference: {steps} BF16 steps, rel {r:.3e}");
            worst = (worst.0.max(steps), worst.1.max(r));
        }
        // Every row stored in full is K09's record, conv window included: what a checkpoint copies.
        for r in (0..rows).filter(|&r| ctl.stores_full(r)) {
            let entry = (ctl.ring_base + 1 + r) % entries;
            let record = dev.record(FACTOR, entry);
            assert!(record == dev.record(K09, entry), "step {step}: the state after row {r}");
            if with_oracle {
                state_meets_the_reference(&format!("step {step}, row {r}"), &record, &oracle.record(0, entry));
            }
            full_drafts += (r > 0) as u32;
        }
        let commit = (rng.next_u64() % rows as u64) as u32;
        dev.commit(commit);
        if with_oracle {
            oracle.commit(commit);
        }
        assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, 0);
    }
    assert!(chains.iter().all(|&n| n > 0) && full_drafts > 0, "chains {chains:?}, {full_drafts} drafts on the grid");
    eprintln!(
        "factor commit, {steps} steps, chains {chains:?}, {full_drafts} drafts on the grid: against the reference ≤ {} BF16 step, output rel ≤ {:.3e}",
        worst.0, worst.1
    );
}

#[test]
fn a_draft_row_writes_only_its_factors_and_the_base_entry_is_only_read() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2, ENTRIES);
    // Row 2 ends on the grid: its state is what a checkpoint would copy.
    for (first, full_rows) in [(START, vec![0u32]), (64 - 3, vec![0, 2])] {
        for side in [K09, FACTOR] {
            let c = SpkStepCtl { position: first, ..dev.ctl(side) };
            dev.set_ctl(side, &SpkStepCtl { ring_base: 1, commit_row: 0, ..c });
        }
        let before: Vec<Vec<u8>> = (0..ENTRIES).map(|e| dev.record(FACTOR, e)).collect();
        dev.inputs(first as usize, 3);
        assert!(dev.decode(FACTOR, 3, true) == dev.decode(K09, 3, false));
        let (head, factors) = (G.head_bytes() as usize, G.factor_floats() as usize * 4);
        let rec = G.recurrent_bytes() as usize;
        for r in 0..3u32 {
            let entry = (2 + r) % ENTRIES;
            let (now, full) = (dev.record(FACTOR, entry), dev.record(K09, entry));
            assert!(now[rec..] == full[rec..], "row {r}: the conv window");
            if full_rows.contains(&r) {
                assert!(now == full, "row {r}: stored in full");
                continue;
            }
            // Factors at the start of each head's share, the rest of the share untouched.
            let was = &before[entry as usize];
            for hh in 0..G.heads as usize {
                let at = hh * head;
                assert!(now[at..at + factors] != was[at..at + factors], "row {r}, head {hh}: factors written");
                assert!(now[at + factors..at + head] == was[at + factors..at + head], "row {r}, head {hh}: the rest untouched");
            }
        }
        assert!(dev.record(FACTOR, 1) == before[1], "the source entry was read, not written");
    }
}

#[test]
fn unsupported_calls_and_rings_the_step_does_not_fit() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2, ENTRIES);
    let a = SpkGdpDecodeArgs { flags: SPK_GDP_FACTOR_COMMIT, ..dev.sides[FACTOR].a };
    // A head whose factors (4·(8 + 8) + 1 = 65 floats) do not fit its share (64 floats).
    let small = SpkGdpDecodeArgs { heads: 1, key_dim: 8, value_dim: 8, householder: 4, ..a };
    for (call, invalid) in
        [(small, false), (SpkGdpDecodeArgs { rows: 9, ..a }, false), (SpkGdpDecodeArgs { rows: 0, ..a }, true), (SpkGdpDecodeArgs { ctl: 0, ..a }, true)]
    {
        match dev.b.launch(&KernelCall::GdpDecode(&call)) {
            Err(BackendError::Invalid(_)) if invalid => {}
            Err(BackendError::Unsupported(_)) if !invalid => {}
            r => panic!("{r:?}"),
        }
    }

    // ring_entries and commit_row are device data: the host cannot refuse, so the kernel stores
    // nothing and raises NUMERIC_FAULT. Four rows would overwrite the base entry; the state three
    // rows back is not in a ring of four once the step before has filled it.
    dev.inputs(0, BUF_ROWS);
    for (rows, commit_row) in [(ENTRIES, 0u32), (BUF_ROWS as u32, 0), (1, 3), (1, 7)] {
        let c = SpkStepCtl { flags_out: 0, commit_row, ..dev.ctl(FACTOR) };
        dev.set_ctl(FACTOR, &c);
        let ring = dev.ring(FACTOR);
        dev.b.launch(&KernelCall::GdpDecode(&SpkGdpDecodeArgs { rows, ..a })).unwrap();
        assert!(dev.ring(FACTOR) == ring, "{rows} rows after commit row {commit_row} wrote to the ring");
        assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, NUMERIC_FAULT);
    }
}

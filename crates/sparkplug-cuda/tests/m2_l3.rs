//! L3 on the device at NemoChonk-Nano's mixer geometry (24 heads, key 128, value 64, three
//! Householder updates, d_model 3072), in the ring of four entries the engine allocates for K = 2:
//! `spk_m2_gdp_decode_factor` followed by later steps produces, bit for bit, the outputs of the
//! device K09 on a full-state ring, and `spk_m2_gdp_materialize` the states K09 stored; both meet
//! `RefM2` (the CPU oracle) within the K09 tolerances of tests/gdp.rs. Also: a padding entry stores
//! nothing, and what is unsupported. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkGdpDecodeArgs, SpkSlotView, SpkStepCtl};
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_cuda::levers::l3_factor_commit::factor_floats;
use sparkplug_cuda::step_graph::{M2Backend, M2Call, RefM2, SPK_CTL_IN_PADDING};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::Rng;

const G: GdpGeom = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
const D: usize = 3072;
const ENTRIES: u32 = 4;
/// Rows of a step: K = 2, so at most three.
const MAX_ROWS: usize = 3;
/// Rows the buffers hold: also the four-row step a ring of four cannot take.
const BUF_ROWS: usize = 4;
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

/// One copy of a slot: its ring (the mixer is the second of two in an entry, so ring_offset is
/// not 0), control block, slot record, output and records scratch.
#[derive(Clone, Copy)]
struct Side {
    a: SpkGdpDecodeArgs,
    ring: Dev,
    ctl: Dev,
    mat: Dev,
}

/// Slot copies on one backend with the same weights, start state and inputs.
struct Rig<B> {
    b: B,
    sides: Vec<Side>,
    entry_bytes: u64,
}

impl<B: Backend + M2Backend> Rig<B> {
    fn new(mut b: B, sides: usize) -> Rig<B> {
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
        let mut ring_bytes: Vec<u8> = (0..ENTRIES as u64 * entry_bytes).map(|i| (i * 31 % 251) as u8).collect();
        let s0: Vec<u8> =
            (0..(g.recurrent_bytes() / 4) as usize).flat_map(|i| (((i + 13) * 2654435761 % 1000) as f32 / 1000.0 * 0.2 - 0.1).to_le_bytes()).collect();
        let w0 = f32_to_bf16_bytes(&gen(g.conv_channels() as usize * 3, 17, 2.0, 0.0));
        let at = (entry_bytes + ring_offset) as usize;
        ring_bytes[at..at + s0.len()].copy_from_slice(&s0);
        ring_bytes[at + s0.len()..at + s0.len() + w0.len()].copy_from_slice(&w0);
        let sides = (0..sides)
            .map(|_| {
                let ring = put(&mut b, &ring_bytes, MemClass::State);
                let sv = SpkSlotView { ring, ring_entries: ENTRIES, recurrent_bytes: entry_bytes, ..Default::default() };
                let slot = put(&mut b, &sv.to_bytes(), MemClass::Control);
                let ctl = put(&mut b, &SpkStepCtl { ring_base: 1, rows: 1, ..Default::default() }.to_bytes(), MemClass::Control);
                let out = put(&mut b, &vec![0u8; BUF_ROWS * g.o_dim() as usize * 2], MemClass::Scratch);
                let records = put(&mut b, &vec![0u8; BUF_ROWS * g.record_bytes() as usize], MemClass::Scratch);
                let mat = put(&mut b, &vec![0u8; g.state_bytes() as usize], MemClass::Scratch);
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
                Side { a, ring, ctl, mat }
            })
            .collect();
        Rig { b, sides, entry_bytes }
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
        let a = SpkGdpDecodeArgs { rows, ..self.sides[side].a };
        if factor {
            self.b.launch_m2(&M2Call::GdpDecodeFactor(a)).unwrap();
        } else {
            self.b.launch(&KernelCall::GdpDecode(&a)).unwrap();
        }
        read(&mut self.b, a.out, rows as u64 * G.o_dim() as u64 * 2)
    }

    fn ctl(&mut self, side: usize) -> SpkStepCtl {
        SpkStepCtl::from_bytes(&read(&mut self.b, self.sides[side].ctl, SpkStepCtl::BYTES as u64))
    }

    fn set_ctl(&mut self, side: usize, c: &SpkStepCtl) {
        self.b.write(self.sides[side].ctl, &c.to_bytes()).unwrap();
    }

    /// What K14 does to the ring fields of every side's control block when row `commit` commits.
    fn commit(&mut self, commit: u32) {
        for side in 0..self.sides.len() {
            let mut c = self.ctl(side);
            c.prev_ring_base = c.ring_base;
            c.ring_base = (c.ring_base + 1 + commit) % ENTRIES;
            c.commit_row = commit;
            self.set_ctl(side, &c);
        }
    }

    /// The mixer's record `[S | conv]` in entry `entry` of a side's ring.
    fn record(&mut self, side: usize, entry: u32) -> Vec<u8> {
        let at = self.sides[side].ring + entry as u64 * self.entry_bytes + self.sides[side].a.ring_offset;
        read(&mut self.b, at, G.state_bytes())
    }

    fn ring(&mut self, side: usize) -> Vec<u8> {
        read(&mut self.b, self.sides[side].ring, ENTRIES as u64 * self.entry_bytes)
    }

    /// `spk_m2_gdp_materialize` of a side into its own record: row `reserved − 1`, or the commit
    /// row for 0.
    fn materialized(&mut self, side: usize, reserved: u32) -> Vec<u8> {
        let s = self.sides[side];
        self.b.launch_m2(&M2Call::GdpMaterialize(SpkGdpDecodeArgs { out: s.mat, reserved, ..s.a })).unwrap();
        read(&mut self.b, s.mat, G.state_bytes())
    }

    /// `spk_m2_gdp_materialize` in place, then the host's zeroing of the chain depth.
    fn materialize_in_place(&mut self, side: usize) {
        let s = self.sides[side];
        self.b.launch_m2(&M2Call::GdpMaterialize(SpkGdpDecodeArgs { out: 0, reserved: 0, ..s.a })).unwrap();
        let mut c = self.ctl(side);
        c.commit_row = 0;
        self.set_ctl(side, &c);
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
fn the_factor_ring_decodes_and_materialises_what_k09_stores_bit_for_bit() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2);
    let mut oracle = Rig::new(RefM2::new(), 1);
    let mut rng = Rng::new(7);
    let mut depths = [0u32; MAX_ROWS];
    let mut worst = (0u32, 0f64);
    for step in 0..40usize {
        let rows = 1 + (rng.next_u64() % MAX_ROWS as u64) as u32;
        dev.inputs(step, rows as usize);
        oracle.inputs(step, rows as usize);
        let want = dev.decode(K09, rows, false);
        let got = dev.decode(FACTOR, rows, true);
        assert!(got == want, "step {step}: outputs of {rows} rows differ from K09");
        let reference = oracle.decode(0, rows, true);
        let (steps, r) = (bf16_steps(&got, &reference), rel(&bf16_slice_to_f32(&got), &bf16_slice_to_f32(&reference)));
        assert!(steps <= 1 && r <= 1e-4, "step {step}: outputs against RefM2: {steps} BF16 steps, rel {r:.3e}");
        worst = (worst.0.max(steps), worst.1.max(r));

        let commit = (rng.next_u64() % rows as u64) as u32;
        dev.commit(commit);
        oracle.commit(commit);
        depths[commit as usize] += 1;
        // The committed state, materialised, is K09's entry at the new base, and so is every
        // earlier row of the step: the recurrent state and the conv window, bit for bit.
        let base = dev.ctl(K09).ring_base;
        let full = dev.record(K09, base);
        let m = dev.materialized(FACTOR, 0);
        assert!(m == full, "step {step}: state after committing row {commit}");
        state_meets_the_reference(&format!("step {step}, commit row {commit}"), &m, &oracle.materialized(0, 0));
        for t in 0..=commit {
            let entry = (base + ENTRIES - commit + t) % ENTRIES;
            assert!(dev.materialized(FACTOR, t + 1) == dev.record(K09, entry), "step {step}: row {t}");
        }
        // Row 0 of the step is stored in full: K09's bytes, conv window included.
        let row0 = (base + ENTRIES - commit) % ENTRIES;
        assert!(dev.record(FACTOR, row0) == dev.record(K09, row0), "step {step}: row 0 entry");
        // Every few steps the host materialises in place (as before a checkpoint store) and
        // zeroes the depth: the base entry is K09's again and the chain restarts from it.
        if step % 9 == 8 && commit > 0 {
            dev.materialize_in_place(FACTOR);
            oracle.materialize_in_place(0);
            assert!(dev.record(FACTOR, base) == full, "step {step}: in-place materialisation");
            let mut c = dev.ctl(K09);
            c.commit_row = 0;
            dev.set_ctl(K09, &c);
        }
    }
    assert!(depths.iter().all(|&n| n > 0), "every chain depth was exercised: {depths:?}");
    eprintln!("L3 at model geometry, 40 steps, depths {depths:?}: against RefM2 ≤ {} BF16 step, output rel ≤ {:.3e}", worst.0, worst.1);
}

#[test]
fn a_draft_row_writes_only_its_factors_and_the_base_entry_is_only_read() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2);
    let before: Vec<Vec<u8>> = (0..ENTRIES).map(|e| dev.record(FACTOR, e)).collect();
    dev.inputs(0, 3);
    assert!(dev.decode(FACTOR, 3, true) == dev.decode(K09, 3, false));
    let (head, factors) = ((G.value_dim * G.key_dim * 4) as usize, factor_floats(&G) as usize * 4);
    let rec = G.recurrent_bytes() as usize;
    // Entry 2 is row 0: the full state. Entries 3 and 0 are rows 1 and 2: factors at the start of
    // each head's share, the rest of the share untouched, the conv window in full.
    assert!(dev.record(FACTOR, 2) == dev.record(K09, 2));
    for entry in [3u32, 0] {
        let (now, full) = (dev.record(FACTOR, entry), dev.record(K09, entry));
        let was = &before[entry as usize];
        for hh in 0..G.heads as usize {
            let at = hh * head;
            assert!(now[at..at + factors] != was[at..at + factors], "entry {entry}, head {hh}: factors written");
            assert!(now[at + factors..at + head] == was[at + factors..at + head], "entry {entry}, head {hh}: the rest untouched");
        }
        assert!(now[rec..] == full[rec..], "entry {entry}: the conv window");
    }
    assert!(dev.record(FACTOR, 1) == before[1], "the source entry was read, not written");
}

#[test]
fn a_padding_entry_stores_nothing() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2);
    for (n, (rows, commit)) in [(3u32, 2u32), (3, 1)].into_iter().enumerate() {
        dev.inputs(n, rows as usize);
        assert!(dev.decode(FACTOR, rows, true) == dev.decode(K09, rows, false));
        if n == 0 {
            dev.commit(commit);
        }
    }
    // The live entry of a batched graph stepped; its padding repeat runs on the same records with
    // the flag set. Its sources are gone (the live entry overwrote them): nothing may reach the ring.
    let ring = dev.ring(FACTOR);
    let mut c = dev.ctl(FACTOR);
    c.flags_in |= SPK_CTL_IN_PADDING;
    dev.set_ctl(FACTOR, &c);
    dev.decode(FACTOR, 3, true);
    assert!(dev.ring(FACTOR) == ring, "a padding entry wrote to the ring");
    assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, 0);
    // The slot goes on as if the padding entry had not run.
    c.flags_in &= !SPK_CTL_IN_PADDING;
    dev.set_ctl(FACTOR, &c);
    dev.commit(1);
    dev.inputs(2, 2);
    assert!(dev.decode(FACTOR, 2, true) == dev.decode(K09, 2, false));
    dev.commit(1);
    let base = dev.ctl(K09).ring_base;
    assert!(dev.materialized(FACTOR, 0) == dev.record(K09, base));
}

#[test]
fn unsupported_calls_and_rings_the_step_does_not_fit() {
    let mut dev = Rig::new(CudaBackend::new().expect("backend"), 2);
    let a = dev.sides[FACTOR].a;
    // A head whose factors (4·(8 + 8) + 1 = 65 floats) do not fit its share (64 floats).
    let small = SpkGdpDecodeArgs { heads: 1, key_dim: 8, value_dim: 8, householder: 4, ..a };
    for call in [M2Call::GdpDecodeFactor(small), M2Call::GdpMaterialize(small)] {
        assert!(matches!(dev.b.launch_m2(&call), Err(BackendError::Unsupported(_))), "{}", call.name());
    }
    assert!(matches!(dev.b.launch_m2(&M2Call::GdpDecodeFactor(SpkGdpDecodeArgs { rows: 9, ..a })), Err(BackendError::Unsupported(_))));
    assert!(matches!(dev.b.launch_m2(&M2Call::GdpDecodeFactor(SpkGdpDecodeArgs { rows: 0, ..a })), Err(BackendError::Invalid(_))));
    assert!(matches!(dev.b.launch_m2(&M2Call::GdpDecodeFactor(SpkGdpDecodeArgs { ctl: 0, ..a })), Err(BackendError::Invalid(_))));

    // ring_entries, commit_row and the target row are device data: the host cannot refuse, so the
    // kernels store nothing and raise NUMERIC_FAULT. Four rows would overwrite the base entry.
    let ring = dev.ring(FACTOR);
    dev.inputs(0, BUF_ROWS);
    dev.b.launch_m2(&M2Call::GdpDecodeFactor(SpkGdpDecodeArgs { rows: BUF_ROWS as u32, ..a })).unwrap();
    assert!(dev.ring(FACTOR) == ring, "a step of 4 rows in a ring of 4 wrote to the ring");
    assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, NUMERIC_FAULT);
    // A row past the commit row, and in place for a row other than the commit row.
    let mut c = dev.ctl(FACTOR);
    c.flags_out = 0;
    c.commit_row = 1;
    dev.set_ctl(FACTOR, &c);
    let mat = read(&mut dev.b, dev.sides[FACTOR].mat, G.state_bytes());
    dev.b.launch_m2(&M2Call::GdpMaterialize(SpkGdpDecodeArgs { out: dev.sides[FACTOR].mat, reserved: 3, ..a })).unwrap();
    assert!(read(&mut dev.b, dev.sides[FACTOR].mat, G.state_bytes()) == mat);
    assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, NUMERIC_FAULT);
    c.flags_out = 0;
    dev.set_ctl(FACTOR, &c);
    dev.b.launch_m2(&M2Call::GdpMaterialize(SpkGdpDecodeArgs { out: 0, reserved: 1, ..a })).unwrap();
    assert!(dev.ring(FACTOR) == ring);
    assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, NUMERIC_FAULT);
    // A depth no step of a ring of four can leave.
    c.flags_out = 0;
    c.commit_row = 3;
    dev.set_ctl(FACTOR, &c);
    dev.b.launch_m2(&M2Call::GdpDecodeFactor(SpkGdpDecodeArgs { rows: 1, ..a })).unwrap();
    assert!(dev.ring(FACTOR) == ring);
    assert_eq!(dev.ctl(FACTOR).flags_out & NUMERIC_FAULT, NUMERIC_FAULT);
}

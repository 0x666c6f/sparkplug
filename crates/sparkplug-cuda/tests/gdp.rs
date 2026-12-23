//! K09/K10 on the device at NemoChonk-Nano's mixer geometry (24 heads, key 128, value 64, three
//! Householder updates, d_model 3072): prefill ≡ decode bit for bit (P-11 at kernel level), and
//! the tolerances of CUDA_KERNELS.md §6.1 against the reference backend, including the state
//! after 256 free-running steps. Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

use sparkplug_core::backend::{Backend, Dev, KernelCall, MemClass, SpkGdpDecodeArgs, SpkGdpPrefillArgs, SpkSlotView, SpkStepCtl, SPK_GDP_FACTOR_COMMIT};
use sparkplug_core::geometry::GdpGeom;
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes};
use sparkplug_core::reference::k09::{step, GdpState, GdpWeights};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_cuda::CudaBackend;

const G: GdpGeom = GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 };
const D: usize = 3072;
/// The ring of the longest windows: the state before a step and after each of its eight rows.
const ENTRIES: u32 = 9;

struct Setup {
    a: SpkGdpDecodeArgs,
    ring: Dev,
    ctl: Dev,
}

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len() as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn bf16<B: Backend>(b: &mut B, v: &[f32]) -> Dev {
    put(b, &f32_to_bf16_bytes(v), MemClass::Scratch)
}

fn read<B: Backend>(b: &mut B, at: Dev, n: u64) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n as usize];
    b.read(at, &mut v).unwrap();
    v
}

/// Deterministic inputs as the kernels see them (BF16 values widened to f32; the recurrent state
/// is f32).
struct Inputs {
    u: Vec<f32>,
    x: Vec<f32>,
    decay_beta: Vec<f32>,
    conv: Vec<f32>,
    decay_params: Vec<f32>,
    o_norm: Vec<f32>,
    s0: Vec<f32>,
    window: Vec<f32>,
}

fn inputs(rows: usize) -> Inputs {
    scaled_inputs(rows, 1.0)
}

/// `inputs` with the activations `u` and the conv window times `loud`.
fn scaled_inputs(rows: usize, loud: f32) -> Inputs {
    let g = G;
    let width = (g.conv_channels() + g.o_dim()) as usize;
    let f = |i: usize, s: f32| ((i * 2654435761) % 1000) as f32 / 1000.0 * s - s / 2.0;
    let gen = |n: usize, off: usize, s: f32, bias: f32| bf16_slice_to_f32(&f32_to_bf16_bytes(&(0..n).map(|i| bias + f(i + off, s)).collect::<Vec<_>>()));
    Inputs {
        u: gen(rows * width, 0, 2.0 * loud, 0.0),
        x: gen(rows * D, 7, 1.0, 0.0),
        decay_beta: gen((g.heads + g.heads * g.householder) as usize * D, 3, 0.1, 0.0),
        conv: gen(g.conv_channels() as usize * 4, 5, 1.0, 0.0),
        decay_params: gen(2 * g.heads as usize, 11, 1.0, 0.0),
        o_norm: gen(g.o_dim() as usize, 0, 0.2, 1.0),
        s0: (0..(g.recurrent_bytes() / 4) as usize).map(|i| f(i + 13, 0.2)).collect(),
        window: gen(g.conv_channels() as usize * 3, 17, 2.0 * loud, 0.0),
    }
}

/// The inputs on a backend, a non-zero state in ring entry 0, and every buffer a launch needs.
fn setup<B: Backend>(b: &mut B, rows: usize) -> Setup {
    setup_with(b, rows, inputs(rows))
}

fn setup_with<B: Backend>(b: &mut B, rows: usize, i: Inputs) -> Setup {
    let g = G;
    let (u, x, decay_beta, conv) = (bf16(b, &i.u), bf16(b, &i.x), bf16(b, &i.decay_beta), bf16(b, &i.conv));
    let (dp, on) = (bf16(b, &i.decay_params), bf16(b, &i.o_norm));
    let out = put(b, &vec![0u8; rows * g.o_dim() as usize * 2], MemClass::Scratch);
    let records = put(b, &vec![0u8; rows * g.record_bytes() as usize], MemClass::Scratch);
    let mut state = vec![0u8; (ENTRIES as u64 * g.state_bytes()) as usize];
    let s0: Vec<u8> = i.s0.iter().flat_map(|v| v.to_le_bytes()).collect();
    state[..s0.len()].copy_from_slice(&s0);
    let w0 = f32_to_bf16_bytes(&i.window);
    state[s0.len()..s0.len() + w0.len()].copy_from_slice(&w0);
    let ring = put(b, &state, MemClass::State);
    let sv = SpkSlotView { ring, ring_entries: ENTRIES, recurrent_bytes: g.state_bytes(), ..Default::default() };
    let slot = put(b, &sv.to_bytes(), MemClass::Control);
    let ctl = put(b, &SpkStepCtl::default().to_bytes(), MemClass::Control);
    let a = SpkGdpDecodeArgs {
        u,
        x,
        out,
        decay_beta,
        conv,
        decay_params: dp,
        o_norm_weight: on,
        ctl,
        slot,
        rows: rows as u32,
        heads: g.heads,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        householder: g.householder,
        d_model: D as u32,
        records,
        ..Default::default()
    };
    Setup { a, ring, ctl }
}

/// What a pass left behind. `y` is the device's gated read before the norm, `[rows][heads·dv]`,
/// taken from the records scratch (meaningless on the reference backend, which has no records).
struct Run {
    state: Vec<u8>,
    checkpoint: Vec<u8>,
    out: Vec<u8>,
    y: Vec<f32>,
}

/// The gated reads of `rows` rows from a records buffer laid out `[head][row][record]`: they sit
/// in the slot of v_0 (k10_prefill.cu).
fn gated_reads(records: &[u8], rows: usize) -> Vec<f32> {
    let g = G;
    let rec = f32_slice(records);
    let (rech, dv) = (g.record_floats() as usize, g.value_dim as usize);
    let voff = ((g.householder as usize + 4) & !3) + (g.householder * g.key_dim) as usize;
    let mut y = vec![0f32; rows * g.o_dim() as usize];
    for h in 0..g.heads as usize {
        for r in 0..rows {
            let at = (h * rows + r) * rech + voff;
            y[r * g.o_dim() as usize + h * dv..][..dv].copy_from_slice(&rec[at..at + dv]);
        }
    }
    y
}

/// Where a pass starts, the ring entry it leaves its state in, and how loud its activations are.
#[derive(Clone, Copy, Debug)]
struct Case {
    start: u64,
    ring_out: u32,
    loud: f32,
}

impl Case {
    const PLAIN: Case = Case { start: 0, ring_out: 1, loud: 1.0 };

    /// The row after which the state is that of the first grid position past `start`.
    fn grid_row(&self) -> usize {
        63 - (self.start % 64) as usize
    }
}

/// One prefill pass over all rows from entry 0 into entry 1, checkpoint at position 64.
fn prefill<B: Backend>(b: &mut B, rows: usize) -> Run {
    prefill_case(b, rows, Case::PLAIN)
}

/// One prefill pass from entry 0, with a checkpoint at the first grid position.
fn prefill_case<B: Backend>(b: &mut B, rows: usize, case: Case) -> Run {
    let g = G;
    let s = setup_with(b, rows, scaled_inputs(rows, case.loud));
    let bitmap = put(b, &1u128.to_le_bytes(), MemClass::Control);
    let cks = put(b, &vec![0u8; g.state_bytes() as usize], MemClass::State);
    let a = s.a;
    let pa = SpkGdpPrefillArgs {
        u: a.u,
        x: a.x,
        out: a.out,
        records: a.records,
        decay_beta: a.decay_beta,
        conv: a.conv,
        decay_params: a.decay_params,
        o_norm_weight: a.o_norm_weight,
        slot: a.slot,
        ring_in: 0,
        ring_out: case.ring_out,
        checkpoint_bitmap: bitmap,
        checkpoint_out: cks,
        start_position: case.start,
        rows: rows as u32,
        heads: g.heads,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        householder: g.householder,
        d_model: D as u32,
        ..Default::default()
    };
    b.launch(&KernelCall::GdpPrefill(&pa)).unwrap();
    Run {
        state: read(b, s.ring + case.ring_out as u64 * g.state_bytes(), g.state_bytes()),
        checkpoint: read(b, cks, g.state_bytes()),
        out: read(b, a.out, rows as u64 * g.o_dim() as u64 * 2),
        y: gated_reads(&read(b, a.records, rows as u64 * g.record_bytes()), rows),
    }
}

/// The same rows one decode step at a time, advancing ring_base as verify_commit does. The
/// checkpoint is the state at the first grid position.
fn decode<B: Backend>(b: &mut B, rows: usize) -> Run {
    decode_case(b, rows, Case::PLAIN)
}

fn decode_case<B: Backend>(b: &mut B, rows: usize, case: Case) -> Run {
    let g = G;
    let s = setup_with(b, rows, scaled_inputs(rows, case.loud));
    let width = (g.conv_channels() + g.o_dim()) as u64;
    let n = ENTRIES as u64;
    let (mut at_grid, mut y) = (vec![], vec![]);
    for r in 0..rows as u64 {
        let c = SpkStepCtl { ring_base: (r % n) as u32, ..Default::default() };
        b.write(s.ctl, &c.to_bytes()).unwrap();
        let step = SpkGdpDecodeArgs { u: s.a.u + r * width * 2, x: s.a.x + r * D as u64 * 2, out: s.a.out + r * g.o_dim() as u64 * 2, rows: 1, ..s.a };
        b.launch(&KernelCall::GdpDecode(&step)).unwrap();
        // Also the sync before the next step rewrites ctl.
        y.extend(gated_reads(&read(b, s.a.records, g.record_bytes()), 1));
        if r as usize == case.grid_row() {
            at_grid = read(b, s.ring + ((r + 1) % n) * g.state_bytes(), g.state_bytes());
        }
    }
    Run {
        state: read(b, s.ring + (rows as u64 % n) * g.state_bytes(), g.state_bytes()),
        checkpoint: at_grid,
        out: read(b, s.a.out, rows as u64 * g.o_dim() as u64 * 2),
        y,
    }
}

/// The reference's outputs before the BF16 store: its step function on the same inputs.
fn reference_out_f32(rows: usize) -> Vec<f32> {
    let g = G;
    let i = inputs(rows);
    let (h, width) = (g.heads as usize, (g.conv_channels() + g.o_dim()) as usize);
    let w = GdpWeights { decay_beta: i.decay_beta, conv: i.conv, a_log: i.decay_params[..h].to_vec(), dt_bias: i.decay_params[h..].to_vec(), o_norm: i.o_norm };
    let mut st = GdpState { s: i.s0, conv: i.window };
    (0..rows).flat_map(|r| step(&mut st, &i.u[r * width..(r + 1) * width], &i.x[r * D..(r + 1) * D], &w, &g)).collect()
}

/// The device's outputs before the BF16 store: its gated reads through the per-head RMSNorm
/// (eps 1e-5) and the norm weight, in f32 on the host.
fn device_out_f32(y: &[f32], rows: usize) -> Vec<f32> {
    let g = G;
    let on = inputs(0).o_norm;
    let dv = g.value_dim as usize;
    let mut out = vec![0f32; y.len()];
    for (group, (yo, o)) in y.chunks_exact(dv).zip(out.chunks_exact_mut(dv)).enumerate() {
        let r = 1.0 / (yo.iter().map(|v| v * v).sum::<f32>() / dv as f32 + 1e-5).sqrt();
        let hh = group % g.heads as usize;
        for a in 0..dv {
            o[a] = yo[a] * r * on[hh * dv + a];
        }
    }
    assert_eq!(out.len(), rows * g.o_dim() as usize);
    out
}

/// Largest distance, in BF16 steps, between two stored BF16 buffers.
fn bf16_steps(a: &[u8], b: &[u8]) -> u32 {
    let ord = |c: &[u8]| {
        let v = u16::from_le_bytes([c[0], c[1]]);
        if v & 0x8000 != 0 {
            -((v & 0x7FFF) as i32)
        } else {
            v as i32
        }
    };
    a.chunks_exact(2).zip(b.chunks_exact(2)).map(|(x, y)| (ord(x) - ord(y)).unsigned_abs()).max().unwrap_or(0)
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

/// (recurrent state as f32, conv window bytes) of one mixer state record.
fn split(state: &[u8]) -> (Vec<f32>, &[u8]) {
    let n = G.recurrent_bytes() as usize;
    (f32_slice(&state[..n]), &state[n..])
}

#[test]
fn p11_prefill_is_bit_identical_to_repeated_decode_steps_on_the_device() {
    let rows = 70;
    let mut b = CudaBackend::new().expect("backend");
    let p = prefill(&mut b, rows);
    let d = decode(&mut b, rows);
    assert!(p.state == d.state, "final state differs");
    assert!(p.checkpoint == d.checkpoint, "checkpoint at 64 differs");
    assert!(p.out == d.out, "outputs differ");
    assert!(split(&p.state).0.iter().any(|&v| v != 0.0));
    // Decode over windows of several rows, whatever their size, reaches the same state as one row
    // per step.
    for window in 2..=8 {
        let s = setup(&mut b, rows);
        let mut base = 0u32;
        for chunk in (0..rows as u64).collect::<Vec<_>>().chunks(window) {
            let (r, n) = (chunk[0], chunk.len() as u32);
            b.write(s.ctl, &SpkStepCtl { ring_base: base, ..Default::default() }.to_bytes()).unwrap();
            let width = (G.conv_channels() + G.o_dim()) as u64;
            let step = SpkGdpDecodeArgs { u: s.a.u + r * width * 2, x: s.a.x + r * D as u64 * 2, out: s.a.out + r * G.o_dim() as u64 * 2, rows: n, ..s.a };
            b.launch(&KernelCall::GdpDecode(&step)).unwrap();
            b.sync().unwrap();
            base = (base + n) % ENTRIES;
        }
        assert!(read(&mut b, s.ring + base as u64 * G.state_bytes(), G.state_bytes()) == d.state, "windows of {window} rows: the state");
        assert!(read(&mut b, s.a.out, rows as u64 * G.o_dim() as u64 * 2) == d.out, "windows of {window} rows: the outputs");
    }
}

/// P-11 where a window's kernel (`k_gdp_prep_scan`) does something else than on the plain window: chunks that start off the
/// grid or hold less than 16 rows, activations past ±64, whose SiLU takes the plain functions (at `loud` 100 one conv output in
/// twelve and one output gate in three; at 1e30 every norm overflows), and a pass that leaves its state in the entry it starts from.
#[test]
fn p11_holds_off_the_grid_for_loud_activations_and_into_the_same_entry() {
    let mut b = CudaBackend::new().expect("backend");
    let cases = [
        (16, Case { start: 48, ..Case::PLAIN }),
        (17, Case { start: 63, ..Case::PLAIN }),
        (31, Case { start: 7, ring_out: 0, ..Case::PLAIN }),
        (70, Case { start: 1_000_001, ring_out: 0, ..Case::PLAIN }),
        (70, Case { start: 15, loud: 100.0, ..Case::PLAIN }),
        (40, Case { start: 33, loud: 1e4, ring_out: 0 }),
        (33, Case { loud: 1e30, ..Case::PLAIN }),
    ];
    for (rows, case) in cases {
        let (p, d) = (prefill_case(&mut b, rows, case), decode_case(&mut b, rows, case));
        assert!(p.state == d.state, "{rows} rows, {case:?}: the final state differs");
        assert!(p.out == d.out, "{rows} rows, {case:?}: the outputs differ");
        assert!(p.y.iter().zip(&d.y).all(|(a, b)| a.to_bits() == b.to_bits()), "{rows} rows, {case:?}: the gated reads differ");
        if case.grid_row() < rows {
            assert!(p.checkpoint == d.checkpoint, "{rows} rows, {case:?}: the checkpoint differs");
        } else {
            assert!(p.checkpoint.iter().all(|&v| v == 0), "{rows} rows, {case:?}: a checkpoint of a position that the pass does not reach");
        }
    }
}

/// §6.1 for one pass: output `rel ≤ 1e-5` before the BF16 store, stored outputs within one BF16
/// step, state `rel ≤ 1e-4`, conv windows exact.
fn meets_the_reference(what: &str, rows: usize, got: &Run, want: &Run) {
    let before_store = rel(&device_out_f32(&got.y, rows), &reference_out_f32(rows));
    let stored = rel(&bf16_slice_to_f32(&got.out), &bf16_slice_to_f32(&want.out));
    // Stored values: one BF16 step at most, except values that are cancellation noise against
    // the output scale (a read near zero keeps its absolute accuracy, not its relative one).
    let w = bf16_slice_to_f32(&want.out);
    let rms = (w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
    let differ: Vec<(u32, f32)> =
        got.out.chunks_exact(2).zip(want.out.chunks_exact(2)).zip(&w).map(|((a, b), y)| (bf16_steps(a, b), *y)).filter(|t| t.0 > 0).collect();
    let steps = differ.iter().filter(|t| t.1.abs() as f64 > 1e-4 * rms).map(|t| t.0).max().unwrap_or(0);
    let noise = differ.iter().filter(|t| t.1.abs() as f64 <= 1e-4 * rms).count();
    let state = rel(&split(&got.state).0, &split(&want.state).0);
    eprintln!(
        "{what}, {rows} rows: out rel {before_store:.3e} before the BF16 store, {stored:.3e} as stored ({} of {} values differ, by ≤ {steps} BF16 step; {noise} of them below 1e-4 of the output rms); state rel {state:.3e}",
        differ.len(),
        w.len()
    );
    assert!(before_store <= 1e-5 && steps <= 1 && stored <= 1e-4 && state <= 1e-4);
    assert!(split(&got.state).1 == split(&want.state).1, "conv windows are raw inputs: exact");
    if !want.checkpoint.is_empty() {
        let ck = rel(&split(&got.checkpoint).0, &split(&want.checkpoint).0);
        assert!(ck <= 1e-4 && split(&got.checkpoint).1 == split(&want.checkpoint).1, "checkpoint rel {ck:.3e}");
    }
}

#[test]
fn prefill_meets_the_reference_at_model_geometry() {
    let rows = 70;
    let got = prefill(&mut CudaBackend::new().expect("backend"), rows);
    let want = prefill(&mut ReferenceBackend::new(), rows);
    meets_the_reference("K10 at model geometry", rows, &got, &want);
}

#[test]
fn the_state_after_256_free_running_steps_meets_the_drift_bound() {
    let rows = 256;
    let got = decode(&mut CudaBackend::new().expect("backend"), rows);
    let want = decode(&mut ReferenceBackend::new(), rows);
    meets_the_reference("K09 at model geometry, free-running", rows, &got, &want);
}

/// `cargo test --release -p sparkplug-cuda --features cuda --test gdp -- --ignored --nocapture`:
/// the time of one K09 launch, by entries and rows of their windows, with and without the longest
/// chain of factor records that a window of as many rows leaves. As in a step, the launches walk
/// 32 mixers, so the weights and the states come from memory and not from the L2.
#[test]
#[ignore = "timing aid"]
fn time_the_step_by_rows() {
    use std::time::Instant;
    const MIXERS: u64 = 32;
    const PASSES: usize = 6;
    const RING: u32 = 9;
    let g = G;
    let mut b = CudaBackend::new().expect("backend");
    let mixers: Vec<Setup> = (0..MIXERS).map(|_| setup(&mut b, 24)).collect();
    let entry_bytes = MIXERS * g.state_bytes();
    let ring = b.alloc(8 * RING as u64 * entry_bytes, MemClass::State).unwrap().dev;
    let views: Vec<u8> = (0..8)
        .flat_map(|e| {
            SpkSlotView { ring: ring + e * RING as u64 * entry_bytes, ring_entries: RING, recurrent_bytes: entry_bytes, ..Default::default() }.to_bytes()
        })
        .collect();
    let slot = put(&mut b, &views, MemClass::Control);
    for (entries, rows) in [(1u32, 1u32), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (3, 3), (4, 2), (8, 1), (8, 2), (8, 3)] {
        let mut line = vec![];
        for chain in if rows > 1 { vec![0, rows - 1] } else { vec![0] } {
            let c = SpkStepCtl { ring_base: 8, commit_row: chain, position: 30, ..Default::default() };
            let ctl = put(&mut b, &c.to_bytes().repeat(entries as usize), MemClass::Control);
            let step = |b: &mut CudaBackend| {
                mixers.iter().zip(0..).try_for_each(|(m, l)| {
                    let own = SpkGdpDecodeArgs { u: mixers[0].a.u, x: mixers[0].a.x, out: mixers[0].a.out, records: mixers[0].a.records, ctl, slot, ..m.a };
                    let ring_offset = l * g.state_bytes();
                    let entry_rows = if entries > 1 { rows } else { 0 };
                    let a = SpkGdpDecodeArgs { ring_offset, rows: entries * rows, entry_rows, flags: SPK_GDP_FACTOR_COMMIT, ..own };
                    b.launch(&KernelCall::GdpDecode(&a))
                })
            };
            if let Err(e) = step(&mut b) {
                line.push(format!("{e}"));
                break;
            }
            b.sync().unwrap();
            let mut us: Vec<f64> = (0..15)
                .map(|_| {
                    let t = Instant::now();
                    (0..PASSES).for_each(|_| step(&mut b).unwrap());
                    b.sync().unwrap();
                    t.elapsed().as_secs_f64() * 1e6 / (PASSES as u64 * MIXERS) as f64
                })
                .collect();
            us.sort_by(f64::total_cmp);
            line.push(format!("{chain} records {:.2} us (best {:.2})", us[us.len() / 2], us[0]));
        }
        println!("K09, {entries} entries of {rows} rows, a launch: {}", line.join(", "));
    }
}

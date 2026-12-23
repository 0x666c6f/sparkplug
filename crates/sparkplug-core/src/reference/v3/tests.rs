//! The kernels through `launch_v3`: numbers worked out by hand, in both row formats, and the bits of
//! the families they extend. What they compute together is held to `sparkplug_models::qwen4` in that
//! crate's `tests/qwen4_program.rs`.
use super::super::ReferenceBackend;
use crate::backend::*;
use crate::backend_v3::*;
use crate::error::BackendError;
use crate::layouts::ExpertGeom;
use crate::numerics::{bf16_slice_to_f32, f32_bytes, f32_slice, f32_to_bf16_bytes, f32_to_e4m3, round_bf16};
use crate::testing::SharedBackend;
use crate::weights::TensorFormat;

mod muse;

const BOTH: [Elem; 2] = [Elem::F32, Elem::Bf16];
const CAPACITY: u64 = 320;
const RING: u32 = 4;

/// A backend and one slot of [`CAPACITY`] tokens.
struct Rig {
    b: ReferenceBackend,
    e: Elem,
    slot: Dev,
    ctl: Dev,
    view: SpkSlotView,
}

impl Rig {
    /// Bytes of a KV row, of the index keys of a group, and of a ring entry.
    fn new(e: Elem, kv_row: u64, key: u64, recurrent: u64) -> Rig {
        let mut b = ReferenceBackend::new();
        let mut alloc = |bytes: u64| b.alloc(bytes, MemClass::State).unwrap().dev;
        let mut view = SpkSlotView {
            ring: alloc(RING as u64 * recurrent.max(8)),
            capacity_tokens: CAPACITY,
            kv_layers: 1,
            ring_entries: RING,
            recurrent_bytes: recurrent,
            ..Default::default()
        };
        (view.kv_rows[0], view.index_keys[0]) = (alloc(CAPACITY * kv_row), alloc(CAPACITY * key));
        let (slot, ctl) = (alloc(SpkSlotView::BYTES as u64), alloc(SpkStepCtl::BYTES as u64));
        b.write(slot, &view.to_bytes()).unwrap();
        Rig { b, e, slot, ctl, view }
    }

    fn bytes(&mut self, b: &[u8]) -> Dev {
        let at = self.b.alloc(b.len().max(8) as u64, MemClass::Scratch).unwrap().dev;
        self.b.write(at, b).unwrap();
        at
    }
    fn f32s(&mut self, v: &[f32]) -> Dev {
        self.bytes(&f32_bytes(v))
    }
    fn bf16s(&mut self, v: &[f32]) -> Dev {
        self.bytes(&f32_to_bf16_bytes(v))
    }
    fn u32s(&mut self, v: &[u32]) -> Dev {
        self.bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    /// Rows in the rig's format.
    fn rows(&mut self, v: &[f32]) -> Dev {
        match self.e {
            Elem::Bf16 => self.bf16s(v),
            Elem::F32 => self.f32s(v),
        }
    }
    fn room(&mut self, elements: usize) -> Dev {
        self.b.alloc(elements.max(1) as u64 * 8, MemClass::Scratch).unwrap().dev
    }
    fn matrix(&mut self, n: u32, k: u32, v: &[f32]) -> SpkWeight {
        assert_eq!(v.len(), (n * k) as usize);
        SpkWeight { dev: self.bf16s(v), bytes: 2 * v.len() as u64, format: TensorFormat::RawBf16 as u32, n, k, ..Default::default() }
    }

    fn read(&mut self, at: Dev, bytes: usize) -> Vec<u8> {
        let mut b = vec![0; bytes];
        self.b.read(at, &mut b).unwrap();
        b
    }
    fn get(&mut self, at: Dev, n: usize) -> Vec<f32> {
        match self.e {
            Elem::Bf16 => bf16_slice_to_f32(&self.read(at, 2 * n)),
            Elem::F32 => f32_slice(&self.read(at, 4 * n)),
        }
    }
    fn get_f32s(&mut self, at: Dev, n: usize) -> Vec<f32> {
        f32_slice(&self.read(at, 4 * n))
    }
    fn get_u32s(&mut self, at: Dev, n: usize) -> Vec<u32> {
        self.read(at, 4 * n).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn get_u64s(&mut self, at: Dev, n: usize) -> Vec<u64> {
        self.read(at, 8 * n).chunks(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect()
    }

    fn launch(&mut self, call: V3Call<'_>) -> Result<(), BackendError> {
        self.b.launch_v3(&call)
    }
    fn run(&mut self, call: V3Call<'_>) {
        self.launch(call).unwrap();
    }

    /// A prefill pass from and to ring entry 0.
    fn pass(&self, start_position: u64, rows: u32) -> SpkRowsAt {
        SpkRowsAt { slot: self.slot, start_position, rows, ..Default::default() }
    }
    /// A decode step, whose position and ring entry the control block says.
    fn step(&mut self, position: u64, ring_base: u32, rows: u32) -> SpkRowsAt {
        self.b.write(self.ctl, &SpkStepCtl { position, ring_base, ..Default::default() }.to_bytes()).unwrap();
        SpkRowsAt { ctl: self.ctl, slot: self.slot, from_ctl: 1, rows, ..Default::default() }
    }
    fn entry(&mut self, e: u32) -> Vec<u8> {
        self.read(self.view.ring + e as u64 * self.view.recurrent_bytes, self.view.recurrent_bytes as usize)
    }

    /// Equal to what the numbers by hand say, to the precision of the rig's rows.
    #[track_caller]
    fn close(&self, got: &[f32], want: &[f32]) {
        let tol = if self.e == Elem::F32 { 2e-6 } else { 1.0 / 100.0 };
        assert!(
            got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= tol * b.abs().max(1.0)),
            "{:?}: {got:?}, expected {want:?}",
            self.e
        );
    }
}

/// Numbers of order one, the same on every run.
fn noise(n: usize, salt: u32) -> Vec<f32> {
    (0..n as u32).map(|i| (i.wrapping_mul(7919).wrapping_add(salt.wrapping_mul(104_729)) % 2039) as f32 / 1019.0 - 1.0).collect()
}

/// The reference backend posing as a device.
struct Device(ReferenceBackend, DeviceCaps);

impl Device {
    fn new() -> Device {
        let b = ReferenceBackend::new();
        let caps = DeviceCaps { name: "a device".into(), is_reference: false, ..b.caps().clone() };
        Device(b, caps)
    }
}

impl Backend for Device {
    fn caps(&self) -> &DeviceCaps {
        &self.1
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.0.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.0.free(buf)
    }
    fn adopt(&mut self, region: crate::weights::HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.0.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.0.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.0.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.0.begin_graph()
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.0.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.0.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.0.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.0.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.0.read(src, out)
    }
}

/// A device has none of the operations, and says so by name; a backend that shares the reference one
/// has them all; and a graph records a launch with its arguments, and runs it when it is replayed.
#[test]
fn a_backend_runs_an_operation_or_names_it() {
    let mut device = Device::new();
    let device: &mut dyn Backend = &mut device;
    assert!(V3Op::ALL.iter().all(|op| !device.supports_v3(*op)));
    let said = format!("{:?}", device.require_v3(&[V3Op::QkNorm, V3Op::GatedDelta]).unwrap_err());
    assert!(said.contains("Unsupported") && said.contains("qk_norm (K15), gated_delta (K17) on a device"), "{said}");
    let at = device.alloc(16, MemClass::Scratch).unwrap().dev;
    let softcap = SpkHeadV3Args { logits: at, rows: 1, vocab: 2, multiplier: 1.0, cap: 1.0, ..Default::default() };
    assert!(matches!(device.launch_v3(&V3Call::Head(&softcap)), Err(BackendError::Unsupported(m)) if m.contains("softcap (K13)")));

    let mut shared = SharedBackend::new();
    (&shared as &dyn Backend).require_v3(&V3Op::ALL).unwrap();
    let at = shared.alloc(16, MemClass::Scratch).unwrap().dev;
    shared.write(at, &f32_bytes(&[1.0, 100.0])).unwrap();
    let softcap = SpkHeadV3Args { logits: at, ..softcap };
    let count = |b: &SharedBackend| b.0.lock().unwrap().launch_counts().get("softcap").copied();
    shared.begin_graph().unwrap();
    shared.launch_v3(&V3Call::Head(&softcap)).unwrap();
    let g = shared.end_graph().unwrap();
    assert_eq!(count(&shared), None);
    shared.run_graph(g).unwrap();
    assert_eq!(count(&shared), Some(1));
    let mut z = [0u8; 8];
    shared.read(at, &mut z).unwrap();
    assert_eq!(f32_slice(&z), [1f32.tanh(), 1.0]);
}

/// Without an epilogue, on BF16 rows, `linear` is K03, to the bit; and the gate multiplies by the
/// sigmoid of what K03 leaves in FP32.
#[test]
fn a_linear_on_bf16_rows_is_k03() {
    const ROWS: u32 = 3;
    let mut r = Rig::new(Elem::Bf16, 8, 8, 8);
    let (n, k) = (32, 64);
    let bf16 = r.matrix(n, k, &noise((n * k) as usize, 1));
    // Any bytes are an INT4 matrix but for the exponents of its scales.
    let stride = crate::layouts::int4_stride(k as u64);
    let codes: Vec<u8> = (0..2 * stride as usize).map(|i| (i * 37 % 251) as u8 & 0x3b).collect();
    let int4 =
        SpkWeight { dev: r.bytes(&codes), bytes: codes.len() as u64, format: TensorFormat::Int4G32T16 as u32, stride_bytes: stride, tile_rows: 16, ..bf16 };
    let (x, add) = (r.rows(&noise((ROWS * k) as usize, 2)), r.rows(&noise((ROWS * n) as usize, 3)));
    let (y, want) = (r.room((ROWS * n) as usize), r.room((ROWS * n) as usize));
    for w in [bf16, int4] {
        let mut k03 = SpkLinearArgs { w, x, y: want, rows: ROWS, ksplit: 1, ..Default::default() };
        r.b.launch(&KernelCall::LinearDecode(&k03)).unwrap();
        let plain = SpkLinearV3Args { w, x, y, rows: ROWS, elem: r.e as u32, ..Default::default() };
        r.run(V3Call::Linear(&plain));
        let bytes = (ROWS * n * 2) as usize;
        let (got, k03_bits) = (r.read(y, bytes), r.read(want, bytes));
        assert!(got == k03_bits && got.iter().any(|&b| b != 0), "format {}", w.format);

        k03.epilogue = SPK_EPI_F32;
        r.b.launch(&KernelCall::LinearDecode(&k03)).unwrap();
        let gates = r.get_f32s(want, (ROWS * n) as usize);
        let gated: Vec<f32> = r.get(add, (ROWS * n) as usize).iter().zip(&gates).map(|(x, &g)| round_bf16(x * crate::numerics::sigmoid(g))).collect();
        r.run(V3Call::Linear(&SpkLinearV3Args { add, epilogue: SPK_V3_EPI_GATE, ..plain }));
        assert_eq!(r.get(y, gated.len()), gated);
    }
}

/// `x · σ(g)`, element by element, in place: half at zero, all of it and nothing at the ends.
#[test]
fn a_gate_scales_each_element_by_its_own_sigmoid() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        let x = [2.0f32, -3.0, 5.0, 1.5, -0.75, 8.0, 0.0, 1.0];
        let g = [0.0f32, 200.0, -200.0, 1.0, -1.0, 0.25, 3.0, -4.0];
        let one = r.matrix(4, 4, &(0..16).map(|i| (i % 5 == 0) as u8 as f32).collect::<Vec<_>>());
        let (at, gate) = (r.rows(&[&x[..], &[7.0]].concat()), r.rows(&g));
        r.run(V3Call::Linear(&SpkLinearV3Args { w: one, x: gate, y: at, add: at, epilogue: SPK_V3_EPI_GATE, rows: 2, elem: e as u32, ..Default::default() }));
        let y = r.get(at, 9);
        assert_eq!([y[0], y[1], y[2], y[6], y[8]], [1.0, -3.0, 0.0, 0.0, 7.0], "{y:?}");
        r.close(&y[..8], &x.iter().zip(g).map(|(x, g)| (*x as f64 / (1.0 + (-g as f64).exp())) as f32).collect::<Vec<_>>());
    }
}

/// Two rows of two streams of two elements through a mix of rank one: a gated residual, worked out
/// by hand. The second row is the first with its streams swapped, and so are the rows that read them.
#[test]
fn a_gated_residual_by_hand() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        let elem = e as u32;
        // The low rank reads the first element and the last; the first stream's gain reads nothing, the
        // second's the third element.
        let mix_in = r.matrix(3, 4, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
        // By element, its streams side by side.
        let mix_out = r.matrix(4, 1, &[0.0, -1.0, 1.0, 2.0]);
        let streams = r.rows(&[7.0, 1.0, 5.0, -5.0, 14.0, 2.0, 50.0, -50.0]);
        let (weight, n, low, x) = (r.f32s(&[1.0, 2.0, 1.0, 1.0]), r.room(8), r.room(6), r.room(4));
        let norm = SpkStreamMixArgs { streams, weight, out: n, ops: SPK_V3_MIX_NORM, rows: 2, branches: 2, d_model: 2, elem, ..Default::default() };
        r.run(V3Call::StreamMix(&norm));
        // Root mean squares of 5, and of 10 and 50: the mix reads the same in both rows.
        let got = r.get(n, 8);
        r.close(&got, &[1.4, 0.4, 1.0, -1.0, 1.4, 0.4, 1.0, -1.0]);
        r.run(V3Call::Linear(&SpkLinearV3Args {
            w: mix_in,
            x: n,
            y: low,
            epilogue: SPK_V3_EPI_MIX_IN,
            rows: 2,
            branches: 2,
            rank: 1,
            elem,
            ..Default::default()
        }));
        r.run(V3Call::Linear(&SpkLinearV3Args {
            w: mix_out,
            x: low,
            x_stride: 3,
            y: x,
            add: n,
            epilogue: SPK_V3_EPI_MIX_OUT,
            rows: 2,
            branches: 2,
            elem,
            ..Default::default()
        }));
        let got = [r.get(low, 6), r.get(x, 4)].concat();
        let (low_and_gains, input) = ([0.109_967, 1.0, 1.462_117], [0.586_268, -0.171_888]);
        r.close(&got, &[&low_and_gains[..], &low_and_gains, &input, &input].concat());

        // The gains are the end of a row of the first product. The norm reads what the write left.
        let update = r.rows(&[10.0, -10.0, 0.0, 1.0]);
        let gains = low + e.bytes();
        r.run(V3Call::StreamMix(&SpkStreamMixArgs { update, gains, gain_stride: 3, ops: SPK_V3_MIX_WRITE | SPK_V3_MIX_NORM, ..norm }));
        let got = r.get(streams, 8);
        r.close(&got, &[17.0, -9.0, 19.621_17, -19.621_17, 14.0, 3.0, 50.0, -48.537_883]);
        let root = 185f32.sqrt();
        let got = r.get(n, 4);
        r.close(&got, &[17.0 / root, -18.0 / root, 1.0, -1.0]);
    }
}

/// A write and a norm in one launch are a launch of each: the norm reads what the streams hold, not
/// what they would without rounding.
#[test]
fn a_write_and_a_norm_are_one_launch_or_two() {
    for e in BOTH {
        let (rows, d, b) = (3, 16, 4);
        let run = |at_once: bool| {
            let mut r = Rig::new(e, 8, 8, 8);
            let n = rows * b * d;
            let mut a = SpkStreamMixArgs {
                streams: r.rows(&noise(n, 1)),
                update: r.rows(&noise(rows * d, 2)),
                gains: r.rows(&noise(rows * b, 3)),
                weight: r.f32s(&noise(b * d, 4)),
                out: r.room(n),
                eps: 1e-6,
                ops: SPK_V3_MIX_WRITE | SPK_V3_MIX_NORM,
                rows: rows as u32,
                branches: b as u32,
                d_model: d as u32,
                gain_stride: b as u32,
                elem: e as u32,
                ..Default::default()
            };
            if !at_once {
                r.run(V3Call::StreamMix(&SpkStreamMixArgs { ops: SPK_V3_MIX_WRITE, ..a }));
                a.ops = SPK_V3_MIX_NORM;
            }
            r.run(V3Call::StreamMix(&a));
            (r.get(a.streams, n), r.get(a.out, n))
        };
        assert_eq!(run(true), run(false));
    }
}

#[test]
fn embeddings_go_to_every_stream() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        let table = r.matrix(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (ids, streams) = (r.u32s(&[2, 0]), r.room(12));
        let a = SpkEmbedStreamsArgs { table, ids, streams, rows: 2, branches: 3, elem: e as u32, ..Default::default() };
        r.run(V3Call::EmbedStreams(&a));
        assert_eq!(r.get(streams, 12), [5.0, 6.0, 5.0, 6.0, 5.0, 6.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        // Without ids, the tokens of the control block's window.
        let mut ctl = SpkStepCtl::default();
        ctl.window_ids[..2].copy_from_slice(&[1, 3]);
        r.b.write(r.ctl, &ctl.to_bytes()).unwrap();
        r.run(V3Call::EmbedStreams(&SpkEmbedStreamsArgs { ids: 0, ctl: r.ctl, rows: 1, ..a }));
        assert_eq!(r.get(streams, 6), [3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);
        let e = r.launch(V3Call::EmbedStreams(&SpkEmbedStreamsArgs { ids: 0, ctl: r.ctl, ..a })).unwrap_err();
        assert!(e.to_string().contains("token 3 in a vocabulary of 3"), "{e}");
    }
}

/// The softcap bends what is finite and leaves a fault to be seen, on K13's logits as on its own; the
/// head says so to the control block, if there is one.
#[test]
fn a_softcap_does_not_hide_a_fault() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        let z = [0.0f32, 1.0, -8.0, 1e6, f32::INFINITY, f32::NAN];
        let bent = |z: &[f32]| z.iter().map(|&z| (20.0 * (z as f64 * 0.5 / 20.0).tanh()) as f32).collect::<Vec<_>>();
        let logits = r.f32s(&z);
        let a = SpkHeadV3Args { logits, multiplier: 0.5, cap: 20.0, rows: 2, vocab: 3, elem: e as u32, ..Default::default() };
        r.run(V3Call::Head(&a));
        let got = r.get_f32s(logits, 6);
        r.close(&got[..4], &bent(&z[..4]));
        assert!(got[4] == f32::INFINITY && got[5].is_nan(), "{got:?}");

        let head = r.matrix(3, 2, &[1.0, 0.0, 0.0, 1.0, 2.0, 2.0]);
        r.b.write(r.ctl, &SpkStepCtl::default().to_bytes()).unwrap();
        let flags = |r: &mut Rig| SpkStepCtl::from_bytes(&r.read(r.ctl, SpkStepCtl::BYTES)).flags_out;
        let x = r.rows(&[1.0, -3.0, 4.0, 0.5]);
        r.run(V3Call::Head(&SpkHeadV3Args { head, x, ctl: r.ctl, cap: 0.0, ..a }));
        assert_eq!((r.get_f32s(logits, 6), flags(&mut r)), (vec![1.0, -3.0, -4.0, 4.0, 0.5, 9.0], 0));
        r.run(V3Call::Head(&SpkHeadV3Args { head, x, ctl: r.ctl, ..a }));
        let got = r.get_f32s(logits, 6);
        r.close(&got, &bent(&[1.0, -3.0, -4.0, 4.0, 0.5, 9.0]));
        let x = r.rows(&[1.0, 1.0, f32::INFINITY, 1.0]);
        r.run(V3Call::Head(&SpkHeadV3Args { head, x, ..a }));
        assert_eq!(flags(&mut r), 0, "nobody asked");
        r.run(V3Call::Head(&SpkHeadV3Args { head, x, ctl: r.ctl, ..a }));
        assert_eq!(flags(&mut r), CTL_NUMERIC_FAULT);
    }
}

const HQ: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const LAYERS: u32 = 3;
const WIDTH: usize = (HQ + 2 * HKV) * HD;

fn heads(r: &Rig, qkv: Dev, at: SpkRowsAt, ops: u32) -> SpkQkvArgs {
    SpkQkvArgs {
        at,
        qkv,
        q_scale: 1.0,
        ops,
        stride: WIDTH as u32,
        layer: 1,
        layers: LAYERS,
        q_heads: HQ as u32,
        kv_heads: HKV as u32,
        head_dim: HD as u32,
        elem: r.e as u32,
        ..Default::default()
    }
}

/// Every q and k head has a mean square of one after the norm, times `q_scale²` for a query, each
/// head by itself; v is not touched. A head of zeros stays one, and ε holds a tiny one down.
#[test]
fn qk_norm_scales_each_head_by_its_own_length() {
    const ROWS: usize = 2;
    const EPS: f32 = 1e-5;
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        // Heads of lengths 2^h, but for a query of zeros and a key whose square is below ε.
        let mut x: Vec<f32> = noise(ROWS * WIDTH, 3).chunks(HD).enumerate().flat_map(|(h, c)| c.iter().map(move |v| v * (1 << (h % 8)) as f32)).collect();
        x[HD..2 * HD].fill(0.0);
        x[HQ * HD..(HQ + 1) * HD].fill(1.0 / 1024.0);
        let qkv = r.rows(&x);
        let x = r.get(qkv, ROWS * WIDTH);
        let a = SpkQkvArgs { eps: EPS, q_scale: 3.5, ..heads(&r, qkv, SpkRowsAt { rows: ROWS as u32, ..Default::default() }, SPK_V3_QKV_NORM) };
        r.run(V3Call::Qkv(&a));
        let y = r.get(qkv, ROWS * WIDTH);
        for (h, (x, y)) in x.chunks(HD).zip(y.chunks(HD)).enumerate() {
            let head = h % (HQ + 2 * HKV);
            if head >= HQ + HKV {
                assert_eq!(x, y, "head {h} is a value");
                continue;
            }
            let mean = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / HD as f64;
            let factor = if head < HQ { 3.5 } else { 1.0 } / (mean + EPS as f64).sqrt();
            r.close(y, &x.iter().map(|x| (*x as f64 * factor) as f32).collect::<Vec<_>>());
        }
        assert!(y[HD..2 * HD].iter().all(|&v| v == 0.0), "a head of zeros");
        // 2^-20 against an ε of 1e-5: a fifth of the length it would have without.
        assert!((y[HQ * HD] - 0.295).abs() < 0.002, "{}", y[HQ * HD]);

        // Factors of their own for the queries and the keys, which each kind of head shares.
        let (q, k): (Vec<f32>, Vec<f32>) = ((1..=HD).map(|i| i as f32).collect(), (1..=HD).map(|i| -0.5 * i as f32).collect());
        let (qkv, q_weight, k_weight) = (r.rows(&x), r.f32s(&q), r.f32s(&k));
        r.run(V3Call::Qkv(&SpkQkvArgs { qkv, q_weight, k_weight, ..a }));
        let got = r.get(qkv, WIDTH);
        let want: Vec<f32> = y[..WIDTH].iter().enumerate().map(|(i, y)| y * [&q, &q, &q, &q, &k, &k].get(i / HD).map_or(1.0, |w| w[i % HD])).collect();
        r.close(&got, &want);
    }
}

/// On BF16 rows, rotating and appending is K15: the queries and the slot's rows, to the bit. In one
/// launch with the norm a head is rounded once instead of twice.
#[test]
fn qkv_append_is_k15() {
    const ROWS: usize = 3;
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let kept = |r: &mut Rig| r.read(r.view.kv_rows[0], (CAPACITY * row) as usize);
    let (mut r, mut k15) = (Rig::new(Elem::Bf16, row, 8, 8), Rig::new(Elem::Bf16, row, 8, 8));
    let x = noise(ROWS * WIDTH, 5);
    let frequencies = [1.0, 0.3, 0.01, 0.0];
    let (qkv, inv_freq) = (r.rows(&x), r.f32s(&frequencies));
    // Rows may begin behind the position of the control block: 12 and 5 further on, or 17.
    let at = SpkRowsAt { start_position: 5, ..r.step(12, 0, ROWS as u32) };
    r.run(V3Call::Qkv(&SpkQkvArgs { inv_freq, ..heads(&r, qkv, at, SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND) }));
    let (want, inv_freq) = (k15.rows(&x), k15.f32s(&frequencies));
    let a = SpkGqaKvArgs {
        qkv: want,
        inv_freq,
        slot: k15.slot,
        start_position: 17,
        ops: SPK_GQA_ROPE_APPEND,
        rows: ROWS as u32,
        layer: 1,
        layers: LAYERS,
        q_heads: HQ as u32,
        kv_heads: HKV as u32,
        head_dim: HD as u32,
        ..Default::default()
    };
    k15.b.launch_dense(&DenseCall::GqaKv(&a)).unwrap();
    assert!(kept(&mut r) == kept(&mut k15));
    for row in 0..ROWS as u64 {
        let queries = |r: &mut Rig, at: Dev| r.read(at + row * 2 * WIDTH as u64, 2 * HQ * HD);
        assert_eq!(queries(&mut r, qkv), queries(&mut k15, want), "row {row}");
    }

    let (one, two, inv_freq) = (r.rows(&x), r.rows(&x), r.f32s(&frequencies));
    let all = SpkQkvArgs { inv_freq, eps: 1e-6, q_scale: 3.0, ..heads(&r, one, r.pass(17, ROWS as u32), 7) };
    r.run(V3Call::Qkv(&all));
    let at_once = (r.get(one, HQ * HD), kept(&mut r));
    r.run(V3Call::Qkv(&SpkQkvArgs { qkv: two, ops: SPK_V3_QKV_NORM, ..all }));
    r.run(V3Call::Qkv(&SpkQkvArgs { qkv: two, ops: SPK_V3_QKV_ROTATE | SPK_V3_QKV_APPEND, ..all }));
    let got = r.get(two, HQ * HD);
    assert!(at_once.0.iter().zip(&got).all(|(a, b)| (a - b).abs() <= 4.0 / 128.0), "{at_once:?}, then {got:?}");
    assert!(at_once.1 != kept(&mut r));
}

/// Without a window, attention over BF16 rows is K16; with one of `w`, a row computes what K16
/// computes in slot rows that begin `w − 1` positions before it: the same sums in the same order, bit
/// for bit. A row with fewer positions behind it computes what K16 does without a window.
#[test]
fn a_window_is_k16_over_the_last_positions() {
    const ROWS: usize = 6;
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let mut r = Rig::new(Elem::Bf16, row, 8, 8);
    r.b.write(r.view.kv_rows[0], &f32_to_bf16_bytes(&noise((64 * row / 2) as usize, 1))).unwrap();
    let (q, out, one, shifted) = (r.rows(&noise(ROWS * WIDTH, 2)), r.room(ROWS * HQ * HD), r.room(ROWS * HQ * HD), r.room(SpkSlotView::BYTES));
    let (hq, hkv, hd) = (HQ as u32, HKV as u32, HD as u32);
    for (base, window) in [(20u64, 0u64), (0, 0), (20, 8), (20, 1), (20, 3), (3, 8), (0, 4)] {
        let a = SpkAttendV3Args {
            at: r.pass(base, ROWS as u32),
            q,
            out,
            stride: WIDTH as u32,
            window: window as u32,
            layer: 1,
            layers: LAYERS,
            q_heads: hq,
            kv_heads: hkv,
            head_dim: hd,
            elem: r.e as u32,
            ..Default::default()
        };
        r.run(V3Call::Attend(&a));
        for i in 0..ROWS as u64 {
            let seen = if window == 0 { base + i + 1 } else { (base + i + 1).min(window) };
            let mut view = r.view;
            view.kv_rows[0] += (base + i + 1 - seen) * row;
            r.b.write(shifted, &view.to_bytes()).unwrap();
            let k16 = SpkGqaAttendArgs {
                qkv: q + i * 2 * WIDTH as u64,
                out: one,
                slot: shifted,
                start_position: seen - 1,
                rows: 1,
                layer: 1,
                layers: LAYERS,
                q_heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                ..Default::default()
            };
            r.b.launch_dense(&DenseCall::GqaAttend(&k16)).unwrap();
            let bytes = 2 * HQ * HD;
            let (got, want) = (r.read(out + i * bytes as u64, bytes), r.read(one, bytes));
            assert_eq!(got, want, "base {base}, window {window}, row {i}");
        }
    }
}

/// In a draft tree a row attends to its own branch: without a window the bits of K16, and with one
/// the last positions of that branch, as if its ancestors were all that came before it.
#[test]
fn a_draft_tree_attends_along_its_branches() {
    const BASE: u64 = 10;
    const PARENTS: [u32; 6] = [SPK_TREE_ROOT, 0, 1, 1, 2, 0];
    let row = gqa_kv_row_bytes(LAYERS, HKV as u32, HD as u32) as u64;
    let mut r = Rig::new(Elem::Bf16, row, 8, 8);
    let kv = r.view.kv_rows[0];
    r.b.write(kv, &f32_to_bf16_bytes(&noise((32 * row / 2) as usize, 1))).unwrap();
    let (q, tree) = (r.rows(&noise(PARENTS.len() * WIDTH, 2)), r.u32s(&PARENTS));
    let (out, one, chain, path_slot) =
        (r.room(PARENTS.len() * HQ * HD), r.room(PARENTS.len() * HQ * HD), r.room(PARENTS.len() * WIDTH), r.room(SpkSlotView::BYTES));
    let other = r.b.alloc(32 * row, MemClass::State).unwrap().dev;
    let mut view = r.view;
    view.kv_rows[0] = other;
    r.b.write(path_slot, &view.to_bytes()).unwrap();
    let (hq, hkv, hd, bytes) = (HQ as u32, HKV as u32, HD as u32, 2 * HQ * HD);
    let (stride, elem) = (WIDTH as u32, r.e as u32);
    let shape = SpkAttendV3Args { stride, layer: 1, layers: LAYERS, q_heads: hq, kv_heads: hkv, head_dim: hd, elem, ..Default::default() };
    for window in [0, 1, 2, 3, 12] {
        r.run(V3Call::Attend(&SpkAttendV3Args { at: r.pass(BASE, PARENTS.len() as u32), q, out, tree, window, ..shape }));
        if window == 0 {
            let slot = r.slot;
            let k16 = SpkGqaAttendArgs {
                qkv: q,
                out: one,
                slot,
                tree,
                start_position: BASE,
                rows: 6,
                layer: 1,
                layers: LAYERS,
                q_heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                ..Default::default()
            };
            r.b.launch_dense(&DenseCall::GqaAttend(&k16)).unwrap();
            assert_eq!(r.read(out, 6 * bytes), r.read(one, 6 * bytes));
        }
        for leaf in 0..PARENTS.len() {
            let mut path = vec![leaf];
            while let Some(&at) = path.last().filter(|&&at| at != 0) {
                path.push(PARENTS[at] as usize);
            }
            path.reverse();
            // The branch as a chain, in a slot of its own.
            let committed = r.read(kv, (BASE * row) as usize);
            r.b.write(other, &committed).unwrap();
            for (i, &j) in path.iter().enumerate() {
                let (kept, query) = (r.read(kv + (BASE + j as u64) * row, row as usize), r.read(q + (j * WIDTH * 2) as u64, WIDTH * 2));
                r.b.write(other + (BASE + i as u64) * row, &kept).unwrap();
                r.b.write(chain + (i * WIDTH * 2) as u64, &query).unwrap();
            }
            let at = SpkRowsAt { slot: path_slot, ..r.pass(BASE, path.len() as u32) };
            r.run(V3Call::Attend(&SpkAttendV3Args { at, q: chain, out: one, window, ..shape }));
            let (got, want) = (r.read(out + (leaf * bytes) as u64, bytes), r.read(one + ((path.len() - 1) * bytes) as u64, bytes));
            assert_eq!(got, want, "window {window}, row {leaf} after {path:?}");
        }
    }
}

/// The arguments of a mixer whose matrices are zero, over `u` and `x`: a token forgets half of what a
/// state holds, writes half of what it has to say (β) and lets through what its gate says; the
/// convolution sees the current token alone. Dimensions are key heads, value heads, their widths,
/// taps, and the width of `x`.
fn still(r: &mut Rig, at: SpkRowsAt, [key_heads, value_heads, key_dim, value_dim, taps, d_model]: [u32; 6], u: &[f32], x: &[f32]) -> SpkGatedDeltaArgs {
    let values = value_heads * value_dim;
    let channels = 2 * key_heads * key_dim + values;
    assert_eq!((u.len(), x.len()), ((at.rows * (channels + values)) as usize, (at.rows * d_model) as usize));
    SpkGatedDeltaArgs {
        at,
        u: r.rows(u),
        x: r.rows(x),
        out: r.room((at.rows * values) as usize),
        decay_beta: r.bf16s(&vec![0.0; (2 * value_heads * d_model) as usize]),
        conv: r.bf16s(&(0..channels * taps).map(|i| (i % taps == taps - 1) as u8 as f32).collect::<Vec<_>>()),
        decay_params: r.bf16s(&vec![0.0; 2 * value_heads as usize]),
        norm: r.bf16s(&vec![1.0; value_dim as usize]),
        window_offset: (values * key_dim * 4) as u64,
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        taps,
        d_model,
        elem: r.e as u32,
        ..Default::default()
    }
}

fn delta_bytes(e: Elem, [key_heads, value_heads, key_dim, value_dim, taps, _]: [u32; 6]) -> u64 {
    let values = value_heads * value_dim;
    (values * key_dim * 4) as u64 + ((2 * key_heads * key_dim + values) * (taps - 1)) as u64 * e.bytes()
}

/// Two tokens with one key through two value heads, worked out by hand.
#[test]
fn a_gated_delta_by_hand() {
    let dims = [1, 2, 4, 2, 2, 2];
    let ln3 = 3f32.ln();
    let key = [100.0, 0.0, 0.0, 0.0];
    let first = [&key[..], &key, &[32.0, 0.0, 0.0, 64.0], &[0.0; 4]].concat();
    // The second token's gates: 3/4, 1/4, open, 1/2.
    let second = [&key[..], &key, &[0.0, 48.0, 96.0, 0.0], &[ln3, -ln3, 100.0, 0.0]].concat();
    let (u, x) = ([first, second].concat(), [1.0, 0.0, 0.0, 1.0]);
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, delta_bytes(e, dims));
        let at = r.step(0, RING - 1, 2);
        let mut a = still(&mut r, at, dims, &u, &x);
        // The second head forgets three quarters, and its second token replaces all it holds of the key.
        (a.decay_params, a.norm) = (r.bf16s(&[0.0, 2f32.ln(), 0.0, 0.0]), r.bf16s(&[1.0, 2.0]));
        a.decay_beta = r.bf16s(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0]);
        r.run(V3Call::GatedDelta(&a));
        // Half of v for the first element of the key, in the entry after the last; then halfway from half
        // of that to [0, 48], and [96, 0] whatever was there.
        let held = |r: &mut Rig, e: u32| f32_slice(&r.entry(e)[..64]);
        let of_the_key = |s: &[f32]| s.iter().step_by(4).copied().collect::<Vec<_>>();
        let (one, two) = (held(&mut r, 0), held(&mut r, 1));
        r.close(&of_the_key(&one), &[16.0, 0.0, 0.0, 32.0]);
        r.close(&of_the_key(&two), &[4.0, 24.0, 96.0, 0.0]);
        // Nothing was written under another key.
        assert!(two.iter().enumerate().all(|(i, s)| i % 4 == 0 || *s == 0.0));
        // The query is the key: o = [8, 0] and [0, 16], normalised [√2, 0] and [0, 2√2], and half of it.
        // Then [2, 12], whose root mean square is √74, and [48, 0].
        let (root, n) = (2f32.sqrt(), 74f32.sqrt());
        let got = r.get(a.out, 8);
        r.close(&got, &[root / 2.0, 0.0, 0.0, root, 2.0 / n * 0.75, 24.0 / n * 0.25, root, 0.0]);

        // The other gate.
        r.b.write(r.view.ring, &vec![0; (RING as u64 * r.view.recurrent_bytes) as usize]).unwrap();
        r.run(V3Call::GatedDelta(&SpkGatedDeltaArgs { gate: SPK_V3_GATE_SILU, ..a }));
        let got = r.get(a.out, 8);
        r.close(&got, &[0.0, 0.0, 0.0, 0.0, 2.0 / n * ln3 * 0.75, -24.0 / n * ln3 * 0.25, 100.0 * root, 0.0]);
    }
}

/// What a state keeps of itself is `exp(−exp(A)·softplus(row·x + dt))`, and an ε is added to the
/// mean square of `S·q̂ / √dk`.
#[test]
fn a_state_fades_and_an_epsilon_holds_it_down() {
    for e in BOTH {
        let dims = [1, 1, 4, 1, 1, 1];
        let mut r = Rig::new(e, 8, 8, delta_bytes(e, dims));
        let key = [100.0, 0.0, 0.0, 0.0];
        let at = SpkRowsAt { ring_out: 1, ..r.pass(0, 1) };
        let mut a = still(&mut r, at, dims, &[&key[..], &key, &[5.0, 100.0]].concat(), &[1.0]);
        // Of the state is left 1 / (1 + e^(½ + ⅝)), and none of the token's v is written.
        (a.decay_beta, a.decay_params, a.eps) = (r.bf16s(&[0.5, -100.0]), r.bf16s(&[0.0, 0.625]), 48.0);
        let left = 1.0 / (1.0 + 1.125f32.exp());
        r.b.write(r.view.ring, &f32_bytes(&[32.0, 0.0, 0.0, 4.0])).unwrap();
        r.run(V3Call::GatedDelta(&a));
        let held = f32_slice(&r.entry(1));
        r.close(&held, &[32.0 * left, 0.0, 0.0, 4.0 * left]);
        // Over √dk, that is 2; the gate is open.
        let (got, o) = (r.get(a.out, 1), 16.0 * left);
        r.close(&got, &[o / (o * o + 48.0).sqrt()]);
    }
}

/// The oldest tap comes first, and what a token leaves for the next ones is what it was before the
/// convolution. Two value heads each write under the key of the key head they share.
#[test]
fn a_convolution_reaches_back_and_value_heads_share_key_heads() {
    for e in BOTH {
        let dims = [1, 1, 1, 1, 3, 1];
        let mut r = Rig::new(e, 8, 8, delta_bytes(e, dims));
        let u: Vec<f32> = [1.0, 2.0, 3.0, 4.0].iter().flat_map(|v| [100.0, 100.0, *v, 0.0]).collect();
        let at = r.step(0, 0, 4);
        let mut a = still(&mut r, at, dims, &u, &[1.0; 4]);
        // β is 1: the state is the last v.
        (a.conv, a.decay_beta) = (r.bf16s(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 10.0, 100.0]), r.bf16s(&[0.0, 100.0]));
        r.run(V3Call::GatedDelta(&a));
        // Four rows over a ring of four: the last is where the first came from.
        let states: Vec<f32> = [1, 2, 3, 0].iter().map(|&e| f32_slice(&r.entry(e)[..4])[0]).collect();
        r.close(&states, &[100.0, 210.0, 321.0, 432.0]);

        let dims = [2, 4, 2, 1, 1, 1];
        let mut r = Rig::new(e, 8, 8, delta_bytes(e, dims));
        // The first key head asks for and writes to the first element, the second for the second.
        let u = [100.0, 0.0, 0.0, 100.0, 100.0, 0.0, 0.0, 100.0, 20.0, 40.0, 60.0, 80.0, 0.0, 0.0, 0.0, 0.0];
        let at = r.pass(0, 1);
        let a = still(&mut r, at, dims, &u, &[1.0]);
        r.run(V3Call::GatedDelta(&a));
        let s = f32_slice(&r.entry(0));
        r.close(&s, &[10.0, 0.0, 20.0, 0.0, 0.0, 30.0, 0.0, 40.0]);
    }
}

/// Keys and picks by hand: groups of two tokens, one group to pick, elements that turn by one radian
/// a position.
#[test]
fn a_group_index_by_hand() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 2 * 2 * e.bytes(), 2 * e.bytes());
        // Rows of two q heads and k.
        let k = [[2.0, 0.0], [0.0, 2.0], [4.0, 0.0], [0.0, 0.0], [1.0, 7.0]];
        let qk: Vec<f32> = k.iter().flat_map(|k| [&[0.0; 4][..], k].concat()).collect();
        let (qk, groups) = (r.rows(&qk), r.room(5));
        // The queries' factors, then the keys'.
        let (weight, inv_freq) = (r.f32s(&[5.0, 5.0, 1.0, 3.0]), r.f32s(&[1.0]));
        // The second of two layers: the slot has their keys side by side.
        let a = SpkGroupIndexArgs {
            at: r.pass(0, 5),
            qk,
            weight,
            inv_freq,
            groups,
            eps: 1e-7,
            layer: 1,
            layers: 2,
            heads: 2,
            dim: 2,
            group: 2,
            group_cap: 1,
            elem: e as u32,
            ..Default::default()
        };
        r.run(V3Call::GroupIndex(&a));
        // The means are [1, 1] and [2, 0], their norms [1, 3] and [√2, 0]; the second begins at 2.
        let (root, keys) = (2f32.sqrt(), r.view.index_keys[0]);
        let got = r.get(keys, 8);
        r.close(&got, &[0.0, 0.0, 1.0, 3.0, 0.0, 0.0, root * 2f32.cos(), root * 2f32.sin()]);
        // A group is there for the token that completes it; of equal scores the older group's is best.
        assert_eq!(r.get_u32s(groups, 5), [u32::MAX, 0, 0, 0, 0]);
        // What the fifth token leaves for the sixth.
        assert_eq!(r.get(r.view.ring, 2), [1.0, 7.0]);
    }
}

/// Scores by hand, over groups of one token that do not turn: the queries are [√2, 0] and [0, −√2]
/// after their norm, then [√2, 0] and [−√2, 0], the products over √2.
#[test]
fn a_score_adds_what_the_heads_like_and_nothing_for_what_they_do_not() {
    for e in BOTH {
        let picks = |q: [f32; 4], cap: u32| {
            let mut r = Rig::new(e, 8, 2 * e.bytes(), 0);
            // Keys of [1, 1], [√2, 0], [−1, 1] and nothing.
            let k = [[3.0, 3.0], [5.0, 0.0], [-2.0, 2.0], [0.0, 0.0]];
            let qk: Vec<f32> = k.iter().flat_map(|k| [&q[..], k].concat()).collect();
            let (qk, weight, inv_freq, groups) = (r.rows(&qk), r.f32s(&[1.0; 4]), r.f32s(&[0.0]), r.room(16));
            let a = SpkGroupIndexArgs {
                at: r.pass(0, 4),
                qk,
                weight,
                inv_freq,
                groups,
                eps: 1e-7,
                layers: 1,
                heads: 2,
                dim: 2,
                group: 1,
                group_cap: cap,
                elem: e as u32,
                ..Default::default()
            };
            r.run(V3Call::GroupIndex(&a));
            r.get_u32s(groups + (3 * cap * 4) as u64, cap as usize)
        };
        // Scores of 1, √2, 0 and 0.
        assert_eq!(picks([3.0, 0.0, 0.0, -5.0], 1), [1]);
        assert_eq!(picks([3.0, 0.0, 0.0, -5.0], 3), [0, 1, 2], "of equal ones the older, in ascending order");
        // The first head likes the first two, the other the third: 1, √2, 1 and 0.
        assert_eq!(picks([3.0, 0.0, -1.0, 0.0], 2), [0, 1]);
        assert_eq!(picks([3.0, 0.0, -1.0, 0.0], 5), [0, 1, 2, 3, u32::MAX]);
    }
}

/// A query turns to its own position, as a key to where its group begins: here a quarter of a turn a
/// token, so that the same query likes the groups that are whole turns behind it.
#[test]
fn a_query_of_the_index_turns_too() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 2 * e.bytes(), 0);
        let (qk, weight, groups) = (r.rows(&[1.0, 0.0, 1.0, 0.0].repeat(6)), r.f32s(&[1.0; 4]), r.room(12));
        let inv_freq = r.f32s(&[std::f32::consts::FRAC_PI_2]);
        let a = SpkGroupIndexArgs {
            at: r.pass(0, 6),
            qk,
            weight,
            inv_freq,
            groups,
            layers: 1,
            heads: 1,
            dim: 2,
            group: 1,
            group_cap: 2,
            elem: e as u32,
            ..Default::default()
        };
        r.run(V3Call::GroupIndex(&a));
        assert_eq!(r.get_u32s(groups, 12)[8..], [0, 4, 1, 5]);
    }
}

/// A key is scored as the slot holds it. Two means of 1 and 1 + 2⁻⁸ are one number in BF16, and of
/// equal scores the older group's is best; in FP32 the second is better. (An ε of 2²⁰ makes the norm a
/// division by 1024.)
#[test]
fn a_key_is_scored_as_it_is_kept() {
    for (e, best) in [(Elem::Bf16, 0), (Elem::F32, 1)] {
        let mut r = Rig::new(e, 8, 2 * 2 * e.bytes(), 2 * e.bytes());
        let qk: Vec<f32> = [1.0, 1.0, 1.0, 1.0 + 1.0 / 128.0].iter().flat_map(|&k| [1.0, 0.0, k, 0.0]).collect();
        let (qk, weight, inv_freq, groups) = (r.rows(&qk), r.f32s(&[1.0; 4]), r.f32s(&[0.0]), r.room(4));
        let eps = 2f32.powi(20);
        let a = SpkGroupIndexArgs {
            at: r.pass(0, 4),
            qk,
            weight,
            inv_freq,
            groups,
            eps,
            layers: 1,
            heads: 1,
            dim: 2,
            group: 2,
            group_cap: 1,
            elem: e as u32,
            ..Default::default()
        };
        r.run(V3Call::GroupIndex(&a));
        assert_eq!(r.get_u32s(groups, 4)[3], best, "{e:?}");
    }
}

/// Two q heads over one KV head: the second token's output worked out by hand, then a token that the
/// index leaves alone with itself.
#[test]
fn gated_attention_over_groups_by_hand() {
    for e in BOTH {
        let mut r = Rig::new(e, 4 * e.bytes(), 8, 8);
        // Two q heads, k, v, and a gate for each element of the output.
        let rows = [
            [1.0, 0.0, 1.0, 0.0, 5.0, 0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 7.0, 7.0, 0.0, 9.0, 30.0, 40.0, 0.0, 100.0, -100.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 5.0, 0.0, 10.0, 20.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (qkv, out) = (r.rows(&rows.concat()), r.room(12));
        let at = r.pass(0, 3);
        let shape =
            SpkQkvArgs { at, qkv, q_scale: 1.0, ops: 5, stride: 12, layers: 1, q_heads: 2, kv_heads: 1, head_dim: 2, elem: e as u32, ..Default::default() };
        r.run(V3Call::Qkv(&shape));
        let groups = r.u32s(&[u32::MAX, 0, 0]);
        let a = SpkAttendV3Args {
            at,
            q: qkv,
            gate: qkv + 8 * e.bytes(),
            out,
            groups,
            stride: 12,
            group: 2,
            group_cap: 1,
            layers: 1,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 2,
            elem: e as u32,
            ..Default::default()
        };
        r.run(V3Call::Attend(&a));
        // Alone, a token attends to itself; its gates are half open. The first head of the second looks
        // for the first key ([√2, 0] each, over √2), its second for both alike.
        let p = 2f32.sqrt().exp() / (2f32.sqrt().exp() + 1.0);
        let second = [(p * 10.0 + (1.0 - p) * 30.0) / 2.0, p * 20.0 + (1.0 - p) * 40.0, 0.0, 15.0];
        // The third sees its own key twice and one at right angles.
        let q = 2.0 * 2f32.sqrt().exp() / (2.0 * 2f32.sqrt().exp() + 1.0);
        let third = [(q * 10.0 + (1.0 - q) * 30.0) / 2.0, (q * 20.0 + (1.0 - q) * 40.0) / 2.0];
        let got = r.get(out, 12);
        r.close(&got, &[&[5.0, 10.0, 5.0, 10.0], &second[..], &third, &third].concat());
        // Not a group, not looked at, however well its key fits.
        r.run(V3Call::Attend(&SpkAttendV3Args { group_cap: 0, ..a }));
        let got = r.get(out + 8 * e.bytes(), 4);
        r.close(&got, &[5.0, 10.0, 5.0, 10.0]);
        // A row does not attend to a group it cannot have been told of.
        let late = r.u32s(&[u32::MAX, 1, 0]);
        let e = r.launch(V3Call::Attend(&SpkAttendV3Args { groups: late, ..a })).unwrap_err();
        assert!(e.to_string().contains("groups [1] for a row that sees 1"), "{e}");
    }
}

/// An FP8B128 record of an expert of one hidden element whose gate reads the first of two elements and
/// whose up projection the second; it answers `out`.
fn expert(out: [f32; 2]) -> Vec<u8> {
    let g = ExpertGeom { n_mid: 1, k_lat: 2 };
    let (at, bytes) = g.fp8_sub_offsets();
    let mut record = vec![0; bytes as usize];
    let one = f32_to_e4m3(1.0);
    (record[0], record[3]) = (one, one);
    record[at[1] as usize..][..8].copy_from_slice(&f32_bytes(&[100.0, 1.0]));
    let scale = out[0].abs().max(out[1].abs());
    for (i, x) in out.iter().enumerate() {
        record[at[2] as usize + i] = f32_to_e4m3(x / scale);
    }
    record[at[3] as usize..][..4].copy_from_slice(&f32_bytes(&[scale]));
    record
}

/// Two routes of three and the shared expert, worked out by hand; a second row the other way round.
#[test]
fn routes_and_experts_by_hand() {
    for e in BOTH {
        let mut r = Rig::new(e, 8, 8, 8);
        let elem = e as u32;
        // Scores of 1, 3 and 1 for the first row, of −1, −3 and −1 for the second. The shared expert's
        // share is one half of it, then all.
        let gate = r.matrix(4, 2, &[1.0, 0.0, 3.0, 0.0, 1.0, 0.0, 100.0, -50.0]);
        let (x, ids, weights) = (r.rows(&[1.0, 2.0, -1.0, -4.0]), r.room(4), r.room(6));
        r.run(V3Call::Route(&SpkRouteV3Args { gate, x, ids, weights, rows: 2, top_k: 2, elem, ..Default::default() }));
        // The heaviest first; of two equal scores the lower id has the last place. The weights are the
        // softmax over the two, not over the three.
        assert_eq!(r.get_u32s(ids, 4), [1, 0, 0, 2]);
        let p = 2f32.exp() / (2f32.exp() + 1.0);
        let got = r.get_f32s(weights, 6);
        r.close(&got, &[p, 1.0 - p, 0.5, 0.5, 0.5, 1.0]);

        let records = [expert([0.0, 0.01]), expert([0.01, 0.0]), expert([9.0, 9.0])].concat();
        let stride_bytes = records.len() as u64 / 3;
        let experts = SpkWeight {
            dev: r.bytes(&records),
            bytes: records.len() as u64,
            format: TensorFormat::Fp8B128 as u32,
            n: 1,
            k: 2,
            stride_bytes,
            ..Default::default()
        };
        let (shared, out) = (r.rows(&[8.0, 4.0, 1.0, 2.0]), r.room(4));
        let a = SpkExpertsV3Args { experts, x, shared, ids, weights, out, rows: 2, top_k: 2, elem, ..Default::default() };
        r.run(V3Call::Experts(&a));
        // SiLU leaves the gate's 100 alone, times 2 and a hundredth; it shuts at −100.
        let got = r.get(out, 4);
        r.close(&got, &[4.0 + 2.0 * p, 2.0 + 2.0 * (1.0 - p), 1.0, 2.0]);
        let ids = r.u32s(&[0, 1, 2, 3]);
        let said = r.launch(V3Call::Experts(&SpkExpertsV3Args { ids, ..a })).unwrap_err().to_string();
        assert!(said.contains("a route to expert 3 of 3"), "{said}");
    }
}

fn hash(at: SpkRowsAt, ids: Dev, out: Dev) -> SpkNgramRowsArgs {
    let mut a = SpkNgramRowsArgs { at, ids, out, max_n: 3, heads_per_n: 1, eos: 2, ..Default::default() };
    a.multipliers[..3].copy_from_slice(&[1, 3, 5]);
    a.head_rows[..2].copy_from_slice(&[3, 5]);
    a.head_offsets[1] = 3;
    a
}

/// The rows of the n-gram table by hand, and what is in them.
#[test]
fn ngram_rows_by_hand() {
    let mut r = Rig::new(Elem::F32, 8, 8, 8);
    let (ids, out) = (r.u32s(&[7, 4, 6, 2, 7]), r.room(10));
    let at = r.step(0, 1, 5);
    r.run(V3Call::NgramRows(&hash(at, ids, out)));
    // Before a text there are two ends of text: 7·1 ⊕ 2·3 = 1, a remainder of 1 by 3; and 1 ⊕ 2·5 = 11,
    // a remainder of 1 by 5, in rows that begin at 3. Then 4 ⊕ 21 = 17 and 17 ⊕ 10 = 27; 6 ⊕ 12 = 10 and
    // 10 ⊕ 35 = 41; 2 ⊕ 18 = 16 and 16 ⊕ 20 = 4. After an end of text it begins again.
    let want = [1, 3 + 1, 2, 3 + 2, 1, 3 + 1, 1, 3 + 4, 1, 3 + 1];
    assert_eq!(r.get_u64s(out, 10), want);
    // The last tokens first, each against the end of text: nothing at all after one.
    let held: Vec<Vec<u8>> = [2, 3, 0, 1, 2].iter().map(|&e| r.entry(e)).collect();
    let context = |a: u32, b: u32| [(a ^ 2).to_le_bytes(), (b ^ 2).to_le_bytes()].concat();
    assert_eq!(held, [context(7, 2), context(4, 7), context(6, 4), context(2, 2), context(7, 2)]);

    // Up to four tokens: 3 ⊕ 6·3 = 17, 17 ⊕ 4·5 = 5 and 5 ⊕ 7·7 = 52.
    let mut four = Rig::new(Elem::F32, 8, 8, 12);
    let (ids, rows) = (four.u32s(&[7, 4, 6, 3]), four.room(12));
    let of_4 = SpkNgramRowsArgs { max_n: 4, multipliers: [1, 3, 5, 7], head_rows: [1 << 20; 16], head_offsets: [0; 16], ..hash(four.pass(0, 4), ids, rows) };
    four.run(V3Call::NgramRows(&of_4));
    assert_eq!(four.get_u64s(rows, 12)[9..], [17, 5, 52]);

    // A table of 8 rows of 2: the codes 0 to 15 of E4M3, times 1024.
    let codes: Vec<u8> = (0..16).collect();
    let table =
        SpkWeight { dev: r.bytes(&codes), bytes: 16, format: TensorFormat::RawE4M3 as u32, n: 8, k: 2, aux: 1024f32.to_bits() as u64, ..Default::default() };
    for e in BOTH {
        r.e = e;
        let rows = r.room(10);
        let a = SpkNgramGatherArgs { table, index: out, out: rows, rows: 5, heads: 2, elem: e as u32, ..Default::default() };
        r.run(V3Call::NgramGather(&a));
        // The smallest codes count 2⁻⁹ each: here 2.
        assert_eq!(r.get(rows, 20), want.iter().flat_map(|&row| [4.0 * row as f32, 4.0 * row as f32 + 2.0]).collect::<Vec<_>>());
    }
    let index = r.bytes(&8u64.to_le_bytes());
    let past = SpkNgramGatherArgs { table, index, out, rows: 1, heads: 1, elem: 2, ..Default::default() };
    assert!(r.launch(V3Call::NgramGather(&past)).unwrap_err().to_string().contains("n-gram row 8 of 8"));
}

/// Two streams of four elements, one that a token's key fits and one that it is the opposite of. The
/// convolution of the first element looks three tokens back in the first stream and at the token
/// itself in the second.
#[test]
fn what_the_ngram_layer_adds_by_hand() {
    for e in BOTH {
        let held = 3 * 8 * e.bytes();
        let mut r = Rig::new(e, 8, 8, held);
        let mut conv = [0.0; 16];
        (conv[0], conv[4 * 2 + 1]) = (100.0, 100.0);
        let (weight, conv) = (r.f32s(&[1.0; 24]), r.bf16s(&conv));
        // The keys are ones, the value is [10, 0, 0, 0] for the first token and [0, 10, 0, 0] after it.
        let kv: Vec<f32> = (0..5).flat_map(|t| [&[1.0; 8][..], &[10.0 * (t == 0) as u8 as f32, 10.0 * (t > 0) as u8 as f32, 0.0, 0.0]].concat()).collect();
        let h = [3.0, 3.0, 3.0, 3.0, -5.0, -5.0, -5.0, -5.0];
        let (kv, streams) = (r.rows(&kv), r.rows(&h.repeat(5)));
        let at = r.pass(0, 5);
        let a = SpkNgramMixArgs { at, kv, streams, weight, conv, branches: 2, d_model: 4, taps: 2, dilation: 3, elem: e as u32, ..Default::default() };
        r.run(V3Call::NgramMix(&a));
        // Normalised, the queries are ones and minus ones: ±4 / √4, and the gates σ(±√2).
        let g = 1.0 / (1.0 + (-2f32.sqrt()).exp());
        let (hit, miss) = (10.0 * g, 10.0 * (1.0 - g));
        // The normalised value is [2, 0, 0, 0] whatever the gate made of it, and 100 · 2 is added to it:
        // at once in the second stream, three tokens later in the first.
        let after = [0.0, hit, 0.0, 0.0, 0.0, miss, 0.0, 0.0];
        let mut added = [[hit, 0.0, 0.0, 0.0, miss + 200.0, 0.0, 0.0, 0.0], after, after, after, after];
        added[3][0] = 200.0;
        let got = r.get(streams, 40);
        r.close(&got, &added.iter().flat_map(|a| a.iter().zip(h).map(|(a, h)| a + h)).collect::<Vec<_>>());

        // A stream at right angles to its key takes half. Its square is no number's root.
        let kv = r.rows(&[&[1.0; 8][..], &[0.0, 0.0, 10.0, 0.0]].concat());
        let streams = r.rows(&[1.0, -1.0, 1.0, -1.0, 2.0, 2.0, -2.0, -2.0]);
        let at = r.pass(5, 1);
        r.run(V3Call::NgramMix(&SpkNgramMixArgs { at, kv, streams, ..a }));
        let got = r.get(streams, 8);
        r.close(&got, &[1.0, -1.0, 6.0, -1.0, 2.0, 2.0, 3.0, -2.0]);
    }
}

/// However rows come, in one pass, in several or one step at a time, over whatever entries of the
/// ring: the same outputs, the same state in the slot, and at the grid positions a pass is asked for
/// the state that a step leaves there. For each operation that keeps something.
#[test]
fn passes_and_steps_leave_the_same_state() {
    const ROWS: u32 = 200;
    type Setup = (Rig, Box<dyn Fn(&mut Rig, SpkRowsAt, u32)>, Vec<(Dev, u64)>);
    // An operation over [`ROWS`] rows of noise: it runs rows `first` on; and where its rows' outputs go.
    let setups: [fn(Elem) -> Setup; 4] = [
        |e| {
            let dims = [2, 4, 4, 3, 4, 6];
            let mut r = Rig::new(e, 8, 8, delta_bytes(e, dims) + 8);
            let (width, d) = (2 * 8 + 2 * 12, 6);
            let at = r.pass(0, ROWS);
            let mut a = still(&mut r, at, dims, &noise(ROWS as usize * width, 1), &noise(ROWS as usize * d, 2));
            (a.decay_beta, a.conv, a.decay_params) = (r.bf16s(&noise(8 * d, 3)), r.bf16s(&noise(28 * 4, 4)), r.bf16s(&noise(8, 5)));
            (a.state_offset, a.window_offset, a.eps) = (8, a.window_offset + 8, 1e-6);
            let (out, row) = (a.out, 12 * e.bytes());
            let run = move |r: &mut Rig, at: SpkRowsAt, first: u32| {
                let row = |base: Dev, width: usize| base + (first as usize * width) as u64 * e.bytes();
                r.run(V3Call::GatedDelta(&SpkGatedDeltaArgs { at, u: row(a.u, width), x: row(a.x, d), out: row(a.out, 12), ..a }));
            };
            (r, Box::new(run), vec![(out, row)])
        },
        |e| {
            let mut r = Rig::new(e, 8, 2 * 4 * e.bytes(), 8 + 2 * 4 * e.bytes());
            let a = SpkGroupIndexArgs {
                qk: r.rows(&noise(ROWS as usize * 12, 6)),
                weight: r.f32s(&noise(8, 7)),
                inv_freq: r.f32s(&[1.0, 0.1]),
                groups: r.room(ROWS as usize * 5),
                ring_offset: 8,
                eps: 1e-6,
                layer: 1,
                layers: 2,
                heads: 2,
                dim: 4,
                group: 3,
                group_cap: 5,
                elem: e as u32,
                ..Default::default()
            };
            let run = move |r: &mut Rig, at: SpkRowsAt, first: u32| {
                r.run(V3Call::GroupIndex(&SpkGroupIndexArgs { at, qk: a.qk + first as u64 * 12 * e.bytes(), groups: a.groups + first as u64 * 20, ..a }));
            };
            let keys = r.view.index_keys[0];
            (r, Box::new(run), vec![(a.groups, 20), (keys, 2 * 4 * e.bytes() / 3)])
        },
        |e| {
            let mut r = Rig::new(e, 8, 8, 16);
            let tokens: Vec<u32> = (0..ROWS).map(|i| i * i % 11).collect();
            let (ids, out) = (r.u32s(&tokens), r.room(2 * ROWS as usize));
            let run = move |r: &mut Rig, at: SpkRowsAt, first: u32| {
                r.run(V3Call::NgramRows(&SpkNgramRowsArgs { ring_offset: 4, ..hash(at, ids + first as u64 * 4, out + first as u64 * 16) }));
            };
            (r, Box::new(run), vec![(out, 16)])
        },
        |e| {
            let (b, d, held) = (2, 3, 2 * 2);
            let mut r = Rig::new(e, 8, 8, 8 + held * 6 * e.bytes());
            let a = SpkNgramMixArgs {
                kv: r.rows(&noise(ROWS as usize * 9, 8)),
                streams: r.rows(&noise(ROWS as usize * 6, 9)),
                weight: r.f32s(&noise(18, 10)),
                conv: r.bf16s(&noise(18, 11)),
                ring_offset: 8,
                eps: 1e-6,
                branches: b,
                d_model: d,
                taps: 3,
                dilation: 2,
                elem: e as u32,
                ..Default::default()
            };
            let (out, row) = (a.streams, 6 * e.bytes());
            let run = move |r: &mut Rig, at: SpkRowsAt, first: u32| {
                let row = |base: Dev, width: u64| base + first as u64 * width * e.bytes();
                r.run(V3Call::NgramMix(&SpkNgramMixArgs { at, kv: row(a.kv, 9), streams: row(a.streams, 6), ..a }));
            };
            (r, Box::new(run), vec![(out, row)])
        },
    ];
    for (op, setup) in setups.iter().enumerate() {
        for e in BOTH {
            let outputs = |r: &mut Rig, to: &[(Dev, u64)]| to.iter().map(|&(at, row)| r.read(at, (ROWS as u64 * row) as usize)).collect::<Vec<_>>();
            // Steps of one row and of three, the ring going round.
            let (mut r, run, to) = setup(e);
            let (mut p, mut base, mut states) = (0, 0, vec![]);
            while p < ROWS {
                let rows = if p % 7 == 0 { 3.min(ROWS - p) } else { 1 };
                let at = r.step(p as u64, base, rows);
                run(&mut r, at, p);
                states.extend((1..=rows).map(|i| r.entry((base + i) % RING)));
                (p, base) = (p + rows, (base + rows) % RING);
            }
            let want = outputs(&mut r, &to);
            assert!(want.iter().all(|w| w.iter().any(|&b| b != 0)) && states[63].iter().any(|&b| b != 0), "operation {op}: nothing computed");

            for passes in [vec![200], vec![64, 136], vec![1, 2, 130, 67], vec![63, 66, 71]] {
                let (mut r, run, to) = setup(e);
                let (bitmap, records) = (r.room(2), r.room(4 * r.view.recurrent_bytes as usize));
                let (mut p, mut entry) = (0u32, 0);
                for rows in passes.iter().copied() {
                    // All grid positions the pass reaches but the second.
                    let first = (p / 64 + 1) * 64;
                    let grid: Vec<u32> = (first..=p + rows).step_by(64).collect();
                    let asked: Vec<u32> = grid.iter().copied().enumerate().filter(|(i, _)| *i != 1).map(|(_, g)| g).collect();
                    let bits = asked.iter().fold(0u128, |b, g| b | 1 << ((g - first) / 64));
                    r.b.write(bitmap, &bits.to_le_bytes()).unwrap();
                    r.b.write(records, &vec![0xaa; 4 * r.view.recurrent_bytes as usize]).unwrap();
                    let at = SpkRowsAt {
                        checkpoint_bitmap: bitmap,
                        checkpoint_out: records,
                        ring_in: entry,
                        ring_out: (entry + 1) % RING,
                        ..r.pass(p as u64, rows)
                    };
                    run(&mut r, at, p);
                    (p, entry) = (p + rows, (entry + 1) % RING);
                    // An operation writes its own part of an entry, which begins at 8 here, or at 4.
                    let own = if op == 2 { 4 } else { 8 };
                    let bytes = r.view.recurrent_bytes as usize;
                    for (i, g) in asked.iter().enumerate() {
                        let record = r.read(records + (i * bytes) as u64, bytes);
                        let end = if op == 2 { 12 } else { bytes };
                        assert!(record[own..end] == states[*g as usize - 1][own..end], "operation {op}, {e:?}, passes {passes:?}: the checkpoint at {g}");
                        assert!(record[..own].iter().chain(&record[end..]).all(|&b| b == 0xaa), "operation {op}: what is not its own");
                    }
                    let unused = r.read(records + (asked.len() * bytes) as u64, bytes);
                    assert!(unused.iter().all(|&b| b == 0xaa), "operation {op}: a checkpoint nobody asked for");
                    assert!(r.entry(entry) == states[p as usize - 1], "operation {op}, {e:?}, passes {passes:?}: the state at {p}");
                }
                assert!(outputs(&mut r, &to) == want, "operation {op}, {e:?}, passes {passes:?}");
            }
        }
    }
}

/// Arguments that cannot be meant are errors, not reads of other memory.
#[test]
fn impossible_arguments_are_refused() {
    let mut r = Rig::new(Elem::F32, 64, 16, 16);
    let (x, w) = (r.room(64), r.matrix(4, 4, &[1.0; 16]));
    let refuse = |r: &mut Rig, call: V3Call<'_>, why: &str| {
        let said = r.launch(call).unwrap_err().to_string();
        assert!(said.contains("Invalid") && said.contains(why), "expected `{why}`: {said}");
    };
    let linear = SpkLinearV3Args { w, x, y: x, rows: 1, elem: 2, ..Default::default() };
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { elem: 3, ..linear }), "rows of format 3");
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { epilogue: 9, ..linear }), "unknown epilogue 9");
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { epilogue: SPK_V3_EPI_MIX_OUT, branches: 3, ..linear }), "3 streams");
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { epilogue: SPK_V3_EPI_MIX_IN, branches: 2, rank: 5, ..linear }), "a rank of 5");
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { w: SpkWeight { n: 5, ..w }, ..linear }), "no matrix [5, 4]");
    refuse(&mut r, V3Call::Linear(&SpkLinearV3Args { x_stride: 3, ..linear }), "rows of 3 elements for a matrix [4, 4]");
    refuse(&mut r, V3Call::Head(&SpkHeadV3Args { head: w, x, logits: x, rows: 1, vocab: 5, elem: 2, ..Default::default() }), "4 rows for 5 logits");

    let qkv =
        SpkQkvArgs { at: r.pass(0, 1), qkv: x, inv_freq: x, ops: 7, stride: 8, layers: 1, q_heads: 2, kv_heads: 1, head_dim: 2, elem: 2, ..Default::default() };
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { stride: 7, ..qkv }), "rows of 7");
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { ops: 8, ..qkv }), "qkv ops 8");
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { layer: 1, ..qkv }), "KV layer 1 of 1");
    let past = r.pass(CAPACITY, 1);
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { at: past, ..qkv }), "in a slot of 320 tokens");
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { at: SpkRowsAt { slot: 0, ..qkv.at }, ..qkv }), "active-slot record");
    refuse(&mut r, V3Call::Qkv(&SpkQkvArgs { at: SpkRowsAt { from_ctl: 1, ..qkv.at }, ..qkv }), "step control block");
    let attend = SpkAttendV3Args { at: qkv.at, q: x, out: x, stride: 8, layers: 1, q_heads: 3, kv_heads: 2, head_dim: 2, elem: 2, ..Default::default() };
    refuse(&mut r, V3Call::Attend(&attend), "3 q heads over 2 KV heads");
    let tree = r.u32s(&[u32::MAX, 1]);
    let pair = SpkRowsAt { rows: 2, ..qkv.at };
    refuse(&mut r, V3Call::Attend(&SpkAttendV3Args { at: pair, tree, q_heads: 2, ..attend }), "after their parents");

    let dims = [1, 1, 2, 1, 2, 1];
    let a = still(&mut r, qkv.at, dims, &[0.0; 6], &[0.0]);
    refuse(&mut r, V3Call::GatedDelta(&a), "of a ring entry of 16 bytes");
    refuse(&mut r, V3Call::GatedDelta(&SpkGatedDeltaArgs { gate: 2, ..a }), "unknown gate 2");
    refuse(&mut r, V3Call::GatedDelta(&SpkGatedDeltaArgs { value_heads: 3, key_heads: 2, ..a }), "3 value heads");
    let out = r.room(64);
    let rows = hash(SpkRowsAt { ring_in: RING, ..qkv.at }, x, out);
    refuse(&mut r, V3Call::NgramRows(&rows), "ring entry 4 of 4");
    refuse(&mut r, V3Call::NgramRows(&SpkNgramRowsArgs { max_n: 5, ..rows }), "up to 5 tokens");
    let nine = SpkRowsAt { rows: 9, ..r.step(0, 0, 1) };
    refuse(&mut r, V3Call::NgramRows(&SpkNgramRowsArgs { at: nine, ids: 0, ..rows }), "the step control block holds 8");
    refuse(
        &mut r,
        V3Call::Route(&SpkRouteV3Args { gate: w, x, ids: x, weights: x, rows: 1, top_k: 4, elem: 2, ..Default::default() }),
        "4 routes to 3 experts",
    );
}

/// A length that a descriptor gives is held to the memory before anything of that size is asked for.
#[test]
fn bytes_that_are_not_there_are_refused_before_there_is_room_for_them() {
    let mut r = Rig::new(Elem::F32, 8, 8, 8);
    let at = r.bytes(&[7; 16]);
    let m: &mut dyn super::Memory = &mut r.b.mem;
    assert_eq!(m.bytes(at, 16).unwrap(), [7; 16]);
    for n in [1 << 46, usize::MAX] {
        assert!(matches!(m.bytes(at, n), Err(BackendError::Invalid(_))), "{n} bytes");
        assert!(matches!(m.f32s(at, n / 4), Err(BackendError::Invalid(_))), "{n} bytes of floats");
    }
}

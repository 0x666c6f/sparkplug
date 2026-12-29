//! What the tests share: the emulated kernels' entry points, line-aligned buffers, synthetic records and
//! routes, and the reference backend on the same memory.
use sparkplug_core::backend::{
    Backend, Dev, KernelCall, SpkColumnsStats, SpkDsaIndexArgs, SpkExpertArgs, SpkLinearArgs, SpkSlotView, SpkSmqaArgs, SpkStepCtl, SpkWeight, SPK_DSA_TOPK, SPK_EPI_F32,
    SPK_ROWS_ALL, SPK_ROWS_COMMIT,
};
use sparkplug_core::geometry::GroupsLayout;
use sparkplug_core::layouts::{mxfp8_stride, ExpertGeom};
use sparkplug_core::numerics::{f32_to_bf16, f32_to_f16, round_bf16};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::weights::{HostRegion, TensorFormat};
use std::ffi::{c_char, c_int, CStr};

#[repr(C)]
pub struct SpkRt {
    _opaque: [u8; 0],
}

/// `SpkP1Scratch` of p1_experts.h.
#[repr(C)]
pub struct SpkP1Scratch {
    pub groups: Dev,
    pub a_codes: Dev,
    pub a_scales: Dev,
    pub h_codes: Dev,
    pub h_scales: Dev,
    pub digits: u32,
    pub profile: u32,
}

/// `SpkSmallCut` of k03_small_m.h.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SpkSmallCut {
    pub slices: u32,
    pub parts: u32,
    pub split: u32,
    pub stagger: u32,
    pub scratch: Dev,
}

/// `SPK_P1_*` of p1_experts.h.
pub const PROFILES: [(&str, u32); 3] = [("sm121", 0), ("wide", 1), ("tall", 2)];

extern "C" {
    pub fn emu_runtime(sms: c_int) -> *mut SpkRt;
    fn emu_last_error(rt: *const SpkRt) -> *const c_char;
    pub fn p1_emu_rounding(mode: c_int);
    pub fn p1_emu_ldmatrix(seed: u64, fault: u32, out: *mut u32);
    pub fn p1_emu_prefill(rt: *mut SpkRt, a: *const SpkExpertArgs, s: *const SpkP1Scratch) -> c_int;
    pub fn p1_emu_decode_a(codes: *const u8, scales: *const u8, rows: u32, k: u32, out: *mut f32);
    pub fn p1_emu_digits(d: u32, x: *const u16, rows: u32, k: u32, q: *mut u8, e: *mut u8);
    pub fn p1_emu_decode_b(d: u32, q: *const u8, e: *const u8, rows: u32, k: u32, out: *mut f32);
    pub fn p1_emu_pad(rt: *mut SpkRt, w: u32, input: *const u8, out: *mut u8, n_experts: u32, rows: u32, top_k: u32) -> c_int;
    fn k03_emu_production(rt: *mut SpkRt, a: *const SpkLinearArgs) -> c_int;
    fn k03_emu_small(rt: *mut SpkRt, a: *const SpkLinearArgs, c: *const SpkSmallCut) -> c_int;
    pub fn k03_emu_code_pair(codes: u32) -> u32;
    fn k11_emu_index(rt: *mut SpkRt, a: *const SpkDsaIndexArgs) -> c_int;
    fn k12_emu_attend(rt: *mut SpkRt, a: *const SpkSmqaArgs) -> c_int;
    fn k11_emu_select(selector: c_int, scores: *const f32, stride: u32, rows: u32, ctl: *const SpkStepCtl, slot: *const SpkSlotView, topk: u32, sel: *mut i32);
    pub fn k08_emu_moe(rt: *mut SpkRt, a: *const SpkExpertArgs) -> c_int;
    pub fn k08_emu_line(rt: *mut SpkRt, a: *const SpkExpertArgs) -> c_int;
    pub fn k08_emu_batch_w1(rt: *mut SpkRt, a: *const SpkExpertArgs) -> c_int;
    pub fn k08_emu_w2_columns(rt: *mut SpkRt, w: *const SpkWeight, image: *mut u8, image_bytes: u64, out: *mut SpkColumnsStats) -> c_int;
    pub fn k08_emu_decode_pair(byte: u32, out_fp4_pair: *mut u32, out_code_pair: *mut u32);
    pub fn k08_emu_e8m0_bits(e: u32, out_k06: *mut u32, out_batch: *mut u32);
    pub fn k08_emu_columns_e2m1_pair(byte: u32) -> u32;
    pub fn emu_fma(a: u32, b: u32, c: u32) -> u32;
    pub fn emu_fmaf(a: u32, b: u32, c: u32) -> u32;
    pub fn emu_mul_add(a: u32, b: u32, c: u32) -> u32;
    pub fn emu_float2int(v: u32) -> i32;
    pub fn emu_float2half(v: u32) -> u16;
    pub fn emu_half2float(h: u16) -> u32;
    pub fn emu_pack_f16(lo: u32, hi: u32) -> u32;
    pub fn emu_pack_bf16(lo: u32, hi: u32) -> u32;
    pub fn emu_barrier_fixture(split: bool);
}

/// # Safety
/// `rt` is a runtime of `emu_runtime`.
pub unsafe fn last_error(rt: *const SpkRt) -> String {
    CStr::from_ptr(emu_last_error(rt)).to_string_lossy().into_owned()
}

#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Line([u8; 128]);

/// Bytes at a line boundary, as device allocations are, with a line behind them that must stay as it is.
pub struct Buf {
    lines: Vec<Line>,
    len: usize,
}

const GUARD: u8 = 0x3C;

impl Buf {
    pub fn new(len: usize) -> Buf {
        Buf { lines: vec![Line([GUARD; 128]); len.div_ceil(128) + 1], len }
    }
    pub fn of(bytes: &[u8]) -> Buf {
        let mut b = Buf::new(bytes.len());
        b.bytes_mut().copy_from_slice(bytes);
        b
    }
    pub fn dev(&self) -> Dev {
        self.lines.as_ptr() as Dev
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const u8, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut u8, self.len) }
    }
    pub fn u16s(&self) -> Vec<u16> {
        self.bytes().chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()
    }
    pub fn f32s(&self) -> Vec<f32> {
        self.bytes().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    pub fn i32s(&self) -> Vec<i32> {
        self.bytes().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    pub fn intact(&self) -> bool {
        let all = unsafe { std::slice::from_raw_parts(self.lines.as_ptr() as *const u8, self.lines.len() * 128) };
        all[self.len..].iter().all(|&b| b == GUARD)
    }
}

pub fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// `experts` MXFP4 records of arbitrary codes, the E8M0 scales from `scale(hash)`.
pub fn records(g: ExpertGeom, experts: usize, salt: u64, scale: impl Fn(u64) -> u8) -> Buf {
    let (so, size) = g.mxfp4_sub_offsets();
    let mut b = Buf::new(experts * size as usize);
    for (i, c) in b.bytes_mut().chunks_mut(8).enumerate() {
        c.copy_from_slice(&hash(salt ^ i as u64).to_le_bytes()[..c.len()]);
    }
    for (e, r) in b.bytes_mut().chunks_exact_mut(size as usize).enumerate() {
        for (lo, hi) in [(so[1], so[2]), (so[3], size)] {
            for (i, s) in r[lo as usize..hi as usize].iter_mut().enumerate() {
                *s = scale(hash(salt ^ 0x5CA1E ^ ((e as u64) << 40) ^ (lo << 8) ^ i as u64));
            }
        }
    }
    b
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub token: u32,
    pub slot: u32,
    pub expert: u32,
    pub weight: f32,
}

/// The record K05 writes for these routes: experts in increasing order, theirs by (token, slot), packed.
pub fn groups(n_experts: u32, rows: u32, top_k: u32, routes: &[Route]) -> Buf {
    let lay = GroupsLayout::new(n_experts, rows, top_k);
    let mut b = Buf::new(lay.bytes() as usize);
    b.bytes_mut().fill(0xEE);
    let mut r = routes.to_vec();
    r.sort_by_key(|r| (r.expert, r.token, r.slot));
    let mut experts: Vec<(u32, i32)> = vec![];
    for x in &r {
        match experts.last_mut() {
            Some((e, c)) if *e == x.expert => *c += 1,
            _ => experts.push((x.expert, 1)),
        }
    }
    let mut put = |off: u64, v: Vec<i32>| {
        for (i, x) in v.iter().enumerate() {
            b.bytes_mut()[off as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
        }
    };
    put(0, vec![experts.len() as i32]);
    put(lay.expert_off(), experts.iter().map(|e| e.0 as i32).collect());
    put(lay.count_off(), experts.iter().map(|e| e.1).collect());
    put(lay.token_off(), r.iter().map(|x| x.token as i32).collect());
    put(lay.slot_off(), r.iter().map(|x| x.slot as i32).collect());
    put(lay.weight_off(), r.iter().map(|x| x.weight.to_bits() as i32).collect());
    b
}

/// One call of K08 over a window, and the same call to the prototype.
pub struct Window {
    pub geom: ExpertGeom,
    pub experts: u32,
    pub rows: u32,
    pub top_k: u32,
    pub records: Buf,
    pub a: Vec<f32>,
    pub routes: Vec<Route>,
}

pub struct Out {
    pub y: Vec<f32>,
    pub out: Vec<f32>,
}

/// Full bit-level outputs of a K08 call (`h` FP16 bits, `y` FP32 values/bits, `out` BF16 bits + f32).
#[derive(Clone, Debug)]
pub struct K08Out {
    pub h: Vec<u16>,
    pub y: Vec<f32>,
    pub y_bits: Vec<u32>,
    pub out: Vec<f32>,
    pub out_bits: Vec<u16>,
}

impl K08Out {
    fn from_bufs(h: &Buf, y: &Buf, out: &Buf) -> Self {
        let y_vals = y.f32s();
        let y_bits = y_vals.iter().map(|v| v.to_bits()).collect();
        K08Out { h: h.u16s(), y: y_vals, y_bits, out: bf16s(out), out_bits: out.u16s() }
    }
}

impl Window {
    /// Activations of a normed latent row: a few large channels, the rest around one.
    pub fn activations(rows: u32, k: usize, salt: u64) -> Vec<f32> {
        (0..rows as usize * k)
            .map(|i| {
                let h = hash(salt ^ (i as u64 * 31 + 7));
                let v = ((h % 20_001) as f32 - 10_000.0) / 10_000.0;
                v * v * v * if h >> 40 & 63 == 0 { 24.0 } else { 3.0 }
            })
            .collect()
    }

    /// What the device tests feed K06 to K08 (../../tests/experts.rs): values of like size …
    pub fn even(rows: u32, k: usize) -> Vec<f32> {
        (0..rows as u64 * k as u64).map(|i| (hash(313 + i) % 4001) as f32 / 1000.0 - 2.0).collect()
    }

    /// … and of sizes 2^-14 to 2^3.
    pub fn spread(rows: u32, k: usize) -> Vec<f32> {
        Window::even(rows, k).iter().enumerate().map(|(i, v)| v * 0.5f32.powi((hash(77 + i as u64) % 18) as i32 - 2)).collect()
    }

    fn args(&self, a: &Buf, groups: &Buf, h: &Buf, y: &Buf, out: &Buf, norm: &Buf) -> SpkExpertArgs {
        let (so, stride) = self.geom.mxfp4_sub_offsets();
        SpkExpertArgs {
            experts: SpkWeight {
                dev: self.records.dev(),
                bytes: stride * self.experts as u64,
                format: TensorFormat::Mxfp4 as u32,
                n: self.geom.n_mid as u32,
                k: self.geom.k_lat as u32,
                stride_bytes: stride,
                sub_offsets: so,
                ..Default::default()
            },
            a: a.dev(),
            groups: groups.dev(),
            h: h.dev(),
            y: y.dev(),
            out: out.dev(),
            latent_norm_weight: norm.dev(),
            eps: 1e-6,
            clamp: 16.0,
            rows: self.rows,
            chunk_rows: 0,
            flags: 0,
            top_k: self.top_k,
        }
    }

    fn buffers(&self) -> (Buf, Buf, Buf, Buf, Buf, Buf) {
        let (r, k, nm, kl) = (self.rows as usize, self.top_k as usize, self.geom.n_mid, self.geom.k_lat);
        let a: Vec<u8> = self.a.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let norm: Vec<u8> = (0..kl).flat_map(|i| ((0x3F80u16) + (i % 5) as u16).to_le_bytes()).collect();
        (
            Buf::of(&a),
            groups(self.experts, self.rows, self.top_k, &self.routes),
            Buf::new(r * k * nm * 2),
            Buf::new(r * k * kl * 4),
            Buf::new(r * kl * 2),
            Buf::of(&norm),
        )
    }

    pub fn reference(&self) -> Out {
        let (a, g, h, y, out, norm) = self.buffers();
        let mut b = ReferenceBackend::new();
        for x in [&a, &g, &h, &y, &out, &norm, &self.records] {
            b.adopt(HostRegion { addr: x.dev(), bytes: x.bytes().len() as u64 }, false).unwrap();
        }
        b.launch(&KernelCall::Mxfp4Moe(&self.args(&a, &g, &h, &y, &out, &norm))).unwrap();
        Out { y: y.f32s(), out: bf16s(&out) }
    }

    /// The prototype on `sms` emulated SMs, or its error message.
    pub fn prototype(&self, sms: i32, digits: u32, profile: u32) -> Result<Out, String> {
        let (a, g, h, y, out, norm) = self.buffers();
        let (r, k, nm, kl) = (self.rows as usize, self.top_k as usize, self.geom.n_mid, self.geom.k_lat);
        let d = digits as usize;
        let (pad, ac, asc, hs) = (Buf::new(g.bytes().len()), Buf::new(r * kl / 2 * d), Buf::new(r * kl / 32), Buf::new(r * k * nm / 32));
        let s = SpkP1Scratch { groups: pad.dev(), a_codes: ac.dev(), a_scales: asc.dev(), h_codes: h.dev(), h_scales: hs.dev(), digits, profile };
        let args = self.args(&a, &g, &h, &y, &out, &norm);
        let rt = unsafe { emu_runtime(sms) };
        if unsafe { p1_emu_prefill(rt, &args, &s) } != 0 {
            return Err(unsafe { last_error(rt) });
        }
        for (name, b) in [("groups", &pad), ("a_codes", &ac), ("a_scales", &asc), ("h", &h), ("h_scales", &hs), ("y", &y), ("out", &out)] {
            assert!(b.intact(), "a write past `{name}`");
        }
        Ok(Out { y: y.f32s(), out: bf16s(&out) })
    }

    fn run_k08(
        &self,
        rt: *mut SpkRt,
        records: &Buf,
        aux: u64,
        flags: u32,
        rec_offset: usize,
        call: unsafe extern "C" fn(*mut SpkRt, *const SpkExpertArgs) -> c_int,
    ) -> Result<K08Out, String> {
        let (a, g, mut h, mut y, mut out, norm) = self.buffers();
        h.bytes_mut().fill(0x55);
        y.bytes_mut().fill(0x55);
        out.bytes_mut().fill(0x55);
        let shifted;
        let rec_dev = if rec_offset == 0 {
            records.dev()
        } else {
            let mut b = Buf::new(records.bytes().len() + rec_offset);
            b.bytes_mut()[rec_offset..].copy_from_slice(records.bytes());
            shifted = b;
            shifted.dev() + rec_offset as u64
        };
        let mut args = self.args(&a, &g, &h, &y, &out, &norm);
        args.experts.dev = rec_dev;
        args.experts.aux = aux;
        args.flags = flags;
        if unsafe { call(rt, &args) } != 0 {
            return Err(unsafe { last_error(rt) });
        }
        for (name, b) in [("a", &a), ("groups", &g), ("h", &h), ("y", &y), ("out", &out), ("norm", &norm)] {
            assert!(b.intact(), "a write past `{name}`");
        }
        Ok(K08Out::from_bufs(&h, &y, &out))
    }

    /// Production K08 (`spk_k_mxfp4_moe`) on `sms` emulated SMs.
    pub fn k08_moe(&self, sms: i32, flags: u32) -> Result<K08Out, String> {
        let rt = unsafe { emu_runtime(sms) };
        self.run_k08(rt, &self.records, 0, flags, 0, k08_emu_moe)
    }

    /// Production K08 on an existing runtime, with optional `aux`, `flags`, and byte offset for `records`.
    ///
    /// # Safety
    /// `rt` must be a valid runtime from `emu_runtime`.
    pub unsafe fn k08_moe_on(&self, rt: *mut SpkRt, records: &Buf, aux: u64, flags: u32, rec_offset: usize) -> Result<K08Out, String> {
        self.run_k08(rt, records, aux, flags, rec_offset, k08_emu_moe)
    }

    /// Forced `k_expert_line` W1/W2 path (`k08_emu_line`) for bit-for-bit comparison with `k08_batch.cu`.
    pub fn k08_line(&self, sms: i32, aux: u64) -> Result<K08Out, String> {
        let rt = unsafe { emu_runtime(sms) };
        self.run_k08(rt, &self.records, aux, 0, 0, k08_emu_line)
    }

    /// Reference backend outputs with exact `h`, `y`, and `out` bits.
    pub fn reference_k08(&self) -> K08Out {
        let (a, g, h, y, out, norm) = self.buffers();
        let mut b = ReferenceBackend::new();
        for x in [&a, &g, &h, &y, &out, &norm, &self.records] {
            b.adopt(HostRegion { addr: x.dev(), bytes: x.bytes().len() as u64 }, false).unwrap();
        }
        b.launch(&KernelCall::Mxfp4Moe(&self.args(&a, &g, &h, &y, &out, &norm))).unwrap();
        K08Out::from_bufs(&h, &y, &out)
    }
}

/// Runs production `spk_rt_w2_columns` (`k08_columns.cu`) on a fresh copy of `records`.
pub fn k08_reorder_w2_columns(experts: u32, geom: ExpertGeom, records: &Buf, at_once: usize) -> Result<(Buf, SpkColumnsStats), String> {
    let (so, stride) = geom.mxfp4_sub_offsets();
    let copy = Buf::of(records.bytes());
    let w2_bytes = (geom.n_mid * geom.k_lat / 2 + geom.k_lat * (geom.n_mid / 32)) as usize;
    let mut image = Buf::new(at_once.max(1) * w2_bytes);
    image.bytes_mut().fill(0x5A);
    let w = SpkWeight {
        dev: copy.dev(),
        bytes: stride * experts as u64,
        format: TensorFormat::Mxfp4 as u32,
        n: geom.n_mid as u32,
        k: geom.k_lat as u32,
        stride_bytes: stride,
        sub_offsets: so,
        ..Default::default()
    };
    let mut stats = SpkColumnsStats::default();
    let rt = unsafe { emu_runtime(48) };
    let st = unsafe { k08_emu_w2_columns(rt, &w, image.bytes_mut().as_mut_ptr(), (at_once * w2_bytes) as u64, &mut stats) };
    assert!(copy.intact() && image.intact(), "a write past W2 columns buffer");
    if st != 0 {
        return Err(unsafe { last_error(rt) });
    }
    Ok((copy, stats))
}

fn bf16s(b: &Buf) -> Vec<f32> {
    b.bytes().chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)).collect()
}

/// Every token takes `top_k` different experts; `skew` sends more of them to the first ones.
pub fn routes(experts: u32, rows: u32, top_k: u32, skew: bool, salt: u64) -> Vec<Route> {
    let mut out = vec![];
    for token in 0..rows {
        let mut order: Vec<u32> = (0..experts).collect();
        order.sort_by_key(|&e| (hash(salt ^ ((token as u64) << 20) ^ e as u64) % 1000) * if skew { 1 + e as u64 } else { 1 });
        for (slot, &expert) in order.iter().take(top_k as usize).enumerate() {
            let h = hash(salt ^ 0xF00 ^ ((token as u64) << 24) ^ slot as u64);
            // Pruned slots, as K05 leaves them: some rows keep fewer routes.
            if slot > 0 && h % 7 == 0 {
                continue;
            }
            out.push(Route { token, slot: slot as u32, expert, weight: 0.02 + (h >> 8) as f32 % 1000.0 / 4000.0 });
        }
    }
    out
}

/// The parameters of the epilogues SPK_EPI_WHT64_HALF and SPK_EPI_CLAMPED_RELU2_BF16.
pub const SIGNS: u64 = 0x9A3C_51F0_77E2_0B6D;
pub const CLAMP: f32 = 16.0;

/// One call of K03 over an MXFP8 matrix [n, k].
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub epilogue: u32,
    /// The one row of the window that is asked for, as after a verification; `None`: all of them.
    pub commit: Option<u32>,
    pub w: Buf,
    pub x: Vec<f32>,
}

impl Linear {
    /// Any E4M3 code but NaN, scales of 2^-9 to 2^-4.
    pub fn new(n: usize, k: usize, rows: usize, epilogue: u32, salt: u64) -> Linear {
        let (stride, codes) = (mxfp8_stride(k as u64) as usize, k * 16);
        let mut w = Buf::new(n / 16 * stride);
        for (i, b) in w.bytes_mut().iter_mut().enumerate() {
            let h = hash(salt ^ 0x3F8 ^ i as u64);
            *b = if i % stride < codes {
                if h as u8 & 0x7F == 0x7F {
                    0x3C
                } else {
                    h as u8
                }
            } else {
                118 + (h % 6) as u8
            };
        }
        Linear { n, k, rows, epilogue, commit: None, w, x: Window::activations(rows as u32, k, salt) }
    }

    /// The same call for row `r` alone.
    pub fn row(&self, r: usize) -> Linear {
        Linear { rows: 1, commit: None, w: Buf::of(self.w.bytes()), x: self.x[r * self.k..(r + 1) * self.k].to_vec(), ..*self }
    }

    /// Bytes of one output row.
    pub fn row_bytes(&self) -> usize {
        self.n * if self.epilogue == SPK_EPI_F32 { 4 } else { 2 }
    }

    /// What SPK_EPI_ADD_BF16 adds, one for every output.
    pub fn addend(&self) -> Vec<f32> {
        Window::activations(self.rows as u32, self.n, 77).into_iter().map(round_bf16).collect()
    }

    fn call(&self, ksplit: u32, run: impl FnOnce(&SpkLinearArgs, [&Buf; 5]) -> Result<(), String>) -> Result<Vec<u8>, String> {
        let bf16 = |v: &[f32]| Buf::of(&v.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect::<Vec<u8>>());
        let (x, add) = (bf16(&self.x), bf16(&self.addend()));
        let mut y = Buf::new(self.rows * self.row_bytes());
        y.bytes_mut().fill(0x11);
        let ctl = SpkStepCtl { commit_row: self.commit.unwrap_or(0), ..Default::default() };
        let ctl = Buf::of(unsafe { std::slice::from_raw_parts(&ctl as *const SpkStepCtl as *const u8, std::mem::size_of::<SpkStepCtl>()) });
        let stride = mxfp8_stride(self.k as u64);
        let a = SpkLinearArgs {
            w: SpkWeight {
                dev: self.w.dev(),
                bytes: self.w.bytes().len() as u64,
                format: TensorFormat::Mxfp8T16 as u32,
                n: self.n as u32,
                k: self.k as u32,
                stride_bytes: stride,
                ..Default::default()
            },
            x: x.dev(),
            y: y.dev(),
            add: add.dev(),
            ctl: ctl.dev(),
            wht_sign_mask: SIGNS,
            clamp: CLAMP,
            epilogue: self.epilogue,
            rows: self.rows as u32,
            row_sel: if self.commit.is_some() { SPK_ROWS_COMMIT } else { 0 },
            ksplit,
            ..Default::default()
        };
        run(&a, [&self.w, &x, &y, &add, &ctl])?;
        assert!(y.intact(), "a write past `y`");
        Ok(y.bytes().to_vec())
    }

    pub fn reference(&self) -> Vec<u8> {
        self.call(0, |a, mem| {
            let mut b = ReferenceBackend::new();
            for x in mem {
                b.adopt(HostRegion { addr: x.dev(), bytes: x.bytes().len() as u64 }, false).map_err(|e| e.to_string())?;
            }
            b.launch(&KernelCall::LinearDecode(a)).map_err(|e| e.to_string())
        })
        .unwrap()
    }

    /// Production's k_linear_decode at a column split of 2, 4 or 8.
    pub fn production(&self, ksplit: u32) -> Vec<u8> {
        self.call(ksplit, |a, _| status(|rt| unsafe { k03_emu_production(rt, a) })).unwrap()
    }

    pub fn small(&self, slices: u32, parts: u32, split: bool, stagger: u32) -> Result<Vec<u8>, String> {
        let scratch = Buf::new(parts as usize * self.rows * self.n * 4);
        let c = SpkSmallCut { slices, parts, split: split as u32, stagger, scratch: scratch.dev() };
        let y = self.call(0, |a, _| status(|rt| unsafe { k03_emu_small(rt, a, &c) }));
        assert!(scratch.intact(), "a write past `scratch`");
        y
    }
}

/// K12 on a device of `sms` SMs, or why its launcher refuses the call.
pub fn attend(sms: i32, a: &SpkSmqaArgs) -> Result<(), String> {
    status_on(sms, |rt| unsafe { k12_emu_attend(rt, a) })
}

/// The production kernel to exercise directly in k11_emu_select.
#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub enum Selector {
    Plain = 0,
    Step = 1,
    Prefill = 2,
}

/// The selection of K11 over made-up scores: rows of `stride` scores, row `r` of a window at `position`.
pub fn select(selector: Selector, scores: &[f32], stride: usize, position: u64, topk: usize) -> Vec<i32> {
    let rows = scores.len() / stride;
    let ctl = SpkStepCtl { position, ..Default::default() };
    let slot = SpkSlotView { capacity_tokens: stride as u64, ..Default::default() };
    let mut sel = Buf::new(rows * topk * 4);
    unsafe {
        k11_emu_select(selector as c_int, scores.as_ptr(), stride as u32, rows as u32, &ctl, &slot, topk as u32, sel.bytes_mut().as_mut_ptr() as *mut i32)
    };
    assert!(sel.intact(), "a write past `sel`");
    sel.i32s()
}

/// K11's selection for the windows of a step, over arbitrary keys.
pub struct Index {
    /// The rows of an entry's window, and each entry's position.
    pub window: usize,
    pub positions: Vec<u64>,
    pub topk: usize,
    keys: Vec<Buf>,
    q: Buf,
    head_w: Buf,
}

impl Index {
    const HEADS: usize = 4;
    const DIM: usize = 128;
    /// Positions a slot holds.
    pub const CAPACITY: usize = 8192;

    /// Any E4M3 code, one position in 50 with a NaN; scales of 2^-3 to 1. With `ties` a key is one of 16.
    pub fn new(window: usize, positions: &[u64], topk: usize, ties: bool, salt: u64) -> Index {
        let record = Self::DIM + 4;
        let key = |entry: usize| {
            let mut b = Buf::new(Self::CAPACITY * record);
            for (p, r) in b.bytes_mut().chunks_exact_mut(record).enumerate() {
                let id = hash(salt ^ ((entry as u64) << 32) ^ p as u64) % if ties { 16 } else { u64::MAX };
                for (d, c) in r[..Self::DIM].iter_mut().enumerate() {
                    let h = hash(id ^ ((d as u64) << 40)) as u8;
                    *c = if h & 0x7F == 0x7F { 0x3C } else { h };
                }
                if id % 50 == 7 {
                    r[(id / 50) as usize % Self::DIM] = 0x7F;
                }
                r[Self::DIM..].copy_from_slice(&2f32.powi(-((id >> 8) as i32 & 3)).to_le_bytes());
            }
            b
        };
        let rows = window * positions.len();
        let value = |i: usize, of: u64| (hash(salt ^ of ^ i as u64) % 4001) as f32 / 1000.0 - 2.0;
        let q: Vec<u8> = (0..rows * Self::HEADS * Self::DIM).flat_map(|i| f32_to_bf16(value(i, 1 << 50)).to_le_bytes()).collect();
        let head_w: Vec<u8> = (0..rows * Self::HEADS).flat_map(|i| value(i, 1 << 51).to_le_bytes()).collect();
        Index { window, positions: positions.to_vec(), topk, keys: (0..positions.len()).map(key).collect(), q: Buf::of(&q), head_w: Buf::of(&head_w) }
    }

    /// `known`: the call says where the rows are, as in prefill, and not the control block.
    fn call(&self, known: bool, run: impl FnOnce(&SpkDsaIndexArgs, Vec<&Buf>) -> Result<(), String>) -> (Vec<i32>, Vec<f32>) {
        fn records<T>(v: &[T]) -> Buf {
            Buf::of(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
        }
        let rows = self.window * self.positions.len();
        let ctl = records(&self.positions.iter().map(|&position| SpkStepCtl { position, ..Default::default() }).collect::<Vec<_>>());
        let slot = records(
            &self
                .keys
                .iter()
                .map(|k| {
                    let mut v = SpkSlotView { capacity_tokens: Self::CAPACITY as u64, kv_layers: 1, ..Default::default() };
                    v.index_keys[0] = k.dev();
                    v
                })
                .collect::<Vec<_>>(),
        );
        let (mut sel, mut scores) = (Buf::new(rows * self.topk * 4), Buf::new(rows * Self::CAPACITY * 4));
        sel.bytes_mut().fill(0x11);
        scores.bytes_mut().fill(0);
        let a = SpkDsaIndexArgs {
            q_idx: self.q.dev(),
            head_w: self.head_w.dev(),
            sel: sel.dev(),
            ctl: ctl.dev(),
            slot: slot.dev(),
            ops: SPK_DSA_TOPK,
            rows: rows as u32,
            topk: self.topk as u32,
            from_ctl: !known as u32,
            start_position: if known { self.positions[0] } else { 0 },
            row_sel: SPK_ROWS_ALL,
            q_heads: 16,
            head_dim: 256,
            idx_heads: Self::HEADS as u32,
            idx_dim: Self::DIM as u32,
            scores: scores.dev(),
            scores_stride: Self::CAPACITY as u32,
            scores_rows: rows as u32,
            entry_rows: if self.positions.len() > 1 { self.window as u32 } else { 0 },
            ..Default::default()
        };
        run(&a, self.keys.iter().chain([&self.q, &self.head_w, &ctl, &slot, &sel, &scores]).collect()).unwrap();
        assert!(sel.intact() && scores.intact(), "a write past `sel` or `scores`");
        (sel.i32s(), scores.f32s())
    }

    /// What the reference backend selects.
    pub fn reference(&self) -> Vec<i32> {
        self.call(false, |a, mem| {
            let mut b = ReferenceBackend::new();
            for x in mem {
                b.adopt(HostRegion { addr: x.dev(), bytes: x.bytes().len() as u64 }, false).map_err(|e| e.to_string())?;
            }
            b.launch(&KernelCall::DsaIndex(a)).map_err(|e| e.to_string())
        })
        .0
    }

    /// Production's selection and scores on a device of `sms` SMs, by the kernels of a step or, for one entry, by those of
    /// a prefill pass of a few rows.
    pub fn production(&self, sms: i32, prefill: bool) -> (Vec<i32>, Vec<f32>) {
        assert!(!prefill || self.positions.len() == 1);
        self.call(prefill, |a, _| status_on(sms, |rt| unsafe { k11_emu_index(rt, a) }))
    }
}

#[cfg(test)]
#[path = "../../../tests/common/scan_scores.rs"]
mod scan_scores;

#[test]
fn the_scores_of_the_scan_are_the_references_sums() {
    // Keep every allocation alive across all launches for the geometry, as the CUDA backend does.
    scan_scores::check(
        Vec::<Buf>::new,
        |buffers, bytes, _| {
            buffers.push(Buf::of(bytes));
            buffers.last().unwrap().dev()
        },
        |buffers, args| {
            status(|rt| unsafe { k11_emu_index(rt, args) }).unwrap();
            assert!(buffers.iter().all(Buf::intact));
            buffers.iter().find(|buf| buf.dev() == args.scores).unwrap().bytes().to_vec()
        },
    );
}

fn status(f: impl FnOnce(*mut SpkRt) -> c_int) -> Result<(), String> {
    status_on(48, f)
}

fn status_on(sms: i32, f: impl FnOnce(*mut SpkRt) -> c_int) -> Result<(), String> {
    let rt = unsafe { emu_runtime(sms) };
    if f(rt) == 0 {
        Ok(())
    } else {
        Err(unsafe { last_error(rt) })
    }
}

#[cfg(test)]
mod division {
    extern "C" {
        fn emu_div(a: u32, b: u32) -> u32;
    }

    const SIGN: u32 = 0x8000_0000;
    const ONE: u32 = 0x3f80_0000;
    const INF: u32 = 0x7f80_0000;
    const NAN: u32 = 0x7fff_ffff; // emu::kNan, a host convention

    fn check(a: u32, b: u32, magnitude: u32) {
        for x in [a, a | SIGN] {
            for y in [b, b | SIGN] {
                let expected = if magnitude == NAN { NAN } else { magnitude | ((x ^ y) & SIGN) };
                // SAFETY: the C++ adapter accepts arbitrary FP32 bit patterns.
                assert_eq!(unsafe { emu_div(x, y) }, expected, "{x:#010x} / {y:#010x}");
            }
        }
    }

    #[test]
    fn signs_and_invalid_operations() {
        for (a, b, q) in [(0, 0, NAN), (INF, INF, NAN), (ONE, 0, INF), (INF, 0, INF), (INF, ONE, INF), (0, ONE, 0), (0, INF, 0), (ONE, INF, 0)] {
            check(a, b, q);
        }
        for nan in [INF + 1, 0x7fc1_2345] {
            for v in [0, ONE, INF, nan] {
                check(nan, v, NAN);
                check(v, nan, NAN);
            }
        }
    }

    #[test]
    fn one_rounding_even_at_underflow() {
        let two = 2f32.to_bits();
        check(5f32.to_bits(), 3f32.to_bits(), 0x3fd5_5555); // 5 * rounded(1/3) ends in 56
        check(1, 1, ONE);
        check(1, two + 1, 0);
        check(1, two, 0);
        check(1, two - 1, 1);
        check(3, two, 2);
        check(5, two, 2);
        check(0x00ff_ffff, two, 0x0080_0000); // tie between last subnormal and first normal
        check(INF - 1, ONE, INF - 1);
        check(INF - 1, ONE - 1, INF);
    }

    // Find the two neighbours of positive a/b without division. The larger neighbour at overflow
    // represents 2^128. Even the midpoint times b needs only 25 + 24 bits and fits exactly in FP64.
    fn nearest(a: u32, b: u32) -> u32 {
        let wide = |x| f64::from(f32::from_bits(x));
        let (a, b) = (wide(a), wide(b));
        let (mut lo, mut hi) = (0, INF);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if wide(mid) * b <= a {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let upper = if hi == INF { 2f64.powi(128) } else { wide(hi) };
        let boundary = (wide(lo) + upper) * 0.5 * b;
        if a > boundary || (a == boundary && lo & 1 != 0) {
            hi
        } else {
            lo
        }
    }

    #[test]
    fn every_finite_exponent_pair_against_exact_products() {
        let mut state = 1u32;
        let mut operand = |exp| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (exp << 23) | (state >> 9).max(1)
        };
        for ea in 0u32..255 {
            for eb in 0u32..255 {
                let (a, b) = (operand(ea), operand(eb));
                check(a, b, nearest(a, b));
            }
        }
    }
}

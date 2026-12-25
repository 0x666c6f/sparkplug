//! Kernel parity in situ (CUDA_KERNELS.md §6.1): a backend that runs every launch on the CUDA
//! device *and* on the reference backend, on the same memory, and compares what they wrote.
//!
//! All allocations are host-visible pinned memory with one address on both sides, and weights are
//! adopted host memory, so the reference backend — which treats a device address as a host
//! address — reads the very bytes the kernels read. For each launch the harness saves the
//! launch's output ranges, runs the CUDA kernel, takes its outputs, restores the saved bytes,
//! runs the reference kernel on the identical inputs, compares, and finally leaves the CUDA
//! outputs in place so that the program continues on the device's own results. Every kernel is
//! therefore judged alone, on bit-equal inputs, inside the real program (tiny fixture or
//! NemoChonk-Nano). A family the CUDA build does not implement yet falls back to the reference
//! result and is reported as such.
//!
//! Use this for diagnosis with `bench --suite parity` or `serve --backend shadow --residency registered`.
//! Pinned memory is slower for kernels and every launch is synchronous.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use sparkplug_core::backend::*;
use sparkplug_core::error::BackendError;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::numerics::{bf16_slice_to_f32, f16_slice_to_f32, f32_slice, sigmoid};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::sampled_drafts::{Records, DRAFTS, DRAFT_BYTES, GEN_BYTES, HEADER_BYTES, KEEP};
use sparkplug_core::weights::HostRegion;

use crate::CudaBackend;

/// How one output range is judged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Check {
    /// Byte equality.
    Exact,
    /// BF16 values: `rel ≤ rel`, cosine ≥ `cos`, and (when `ulp > 0`) every element within `ulp`
    /// BF16 steps of the reference.
    Bf16 { rel: f64, cos: f64, ulp: u32 },
    /// BF16 values whose tolerance `pre` (an L2 `rel`) is specified *before* the BF16 store
    /// (§6.1: K02, K09/K10 `out`, K12). A value computed within that tolerance may still be stored
    /// on the neighbouring BF16 number — 2⁻⁸ relative for that one value, far more than `pre` —
    /// so the stored L2 `rel` says little: one flip among a row's 3,072 values gives 1e-5 … 1e-3.
    /// What the bound does imply for stored values, and what is checked:
    ///
    /// * the part of each difference that one BF16 step cannot explain, as an L2 norm relative to
    ///   the reference, is at most `pre` (near zero, where a step is tiny, a difference of
    ///   several steps is still far below `pre` of the output);
    /// * few values differ at all: an error of `pre` moves a value across a rounding boundary
    ///   with probability ≈ 360 · `pre`, so at most `1000 · pre` of the values (and at least 3) may;
    /// * when `ulp > 0`, no value is more than `ulp` steps away.
    Stored { pre: f64, ulp: u32 },
    /// FP16 values.
    F16 { rel: f64, cos: f64 },
    /// f32 values.
    F32 { rel: f64, cos: f64 },
    /// Written by both sides but not comparable (scratch with a backend-specific layout).
    Opaque,
}

/// One range a launch writes.
#[derive(Debug, Clone, Copy)]
pub struct Out {
    pub label: &'static str,
    pub dev: Dev,
    pub bytes: u64,
    pub check: Check,
}

/// Running statistics of one output of one family.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutStats {
    pub compared: u64,
    pub failed: u64,
    pub max_rel: f64,
    pub min_cos: f64,
    pub max_abs: f64,
    pub max_ulp: u32,
    /// Discrete results that differ where the reference's own scores are within the tie gap.
    pub near_ties: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct FamilyStats {
    pub launches: u64,
    /// Launches the CUDA build does not implement (the reference result was used).
    pub reference_only: u64,
    pub outputs: BTreeMap<&'static str, OutStats>,
}

#[derive(Debug, Clone, Default)]
pub struct ParityReport {
    pub families: BTreeMap<&'static str, FamilyStats>,
    /// The first failures, in order (capped).
    pub failures: Vec<String>,
    pub failed: u64,
}

impl ParityReport {
    /// A fixed-width table of the statistics, one line per (family, output).
    pub fn table(&self) -> String {
        let mut s = format!(
            "{:<5} {:<14} {:>8} {:>8} {:>6} {:>11} {:>11} {:>11} {:>5} {:>5}\n",
            "fam", "output", "launches", "compared", "failed", "max_rel", "1-min_cos", "max_abs", "ulp", "ties"
        );
        for (fam, f) in &self.families {
            if f.outputs.is_empty() {
                s += &format!("{:<5} {:<14} {:>8} {:>8}\n", fam, if f.reference_only > 0 { "(reference)" } else { "-" }, f.launches, 0);
            }
            for (label, o) in &f.outputs {
                s += &format!(
                    "{:<5} {:<14} {:>8} {:>8} {:>6} {:>11.3e} {:>11.3e} {:>11.3e} {:>5} {:>5}\n",
                    fam,
                    label,
                    f.launches,
                    o.compared,
                    o.failed,
                    o.max_rel,
                    1.0 - o.min_cos,
                    o.max_abs,
                    o.max_ulp,
                    o.near_ties
                );
            }
        }
        s
    }

    /// Families that ran only on the reference backend.
    pub fn reference_only(&self) -> Vec<&'static str> {
        self.families.iter().filter(|(_, f)| f.reference_only > 0).map(|(k, _)| *k).collect()
    }
}

/// A handle on the report the test keeps while the engine owns the backend.
#[derive(Clone, Default)]
pub struct ParityHandle(Arc<Mutex<ParityReport>>);

impl ParityHandle {
    pub fn snapshot(&self) -> ParityReport {
        self.0.lock().unwrap().clone()
    }
    pub fn reset(&self) {
        *self.0.lock().unwrap() = ParityReport::default();
    }
}

pub struct ShadowBackend {
    cuda: CudaBackend,
    refb: ReferenceBackend,
    report: ParityHandle,
    /// Fail the launch (and so the request) on the first tolerance violation.
    pub strict: bool,
    /// Compare only every n-th launch of a family (1 = all); the others run on CUDA alone.
    pub every: u64,
}

fn draft_logits(a: &SpkHeadArgs, first: u64, count: u64, check: Check) -> impl Iterator<Item = Out> {
    let v = a.head.n as u64;
    let pitch = (v + SPK_M2_SCREEN_BLOCKS as u64) * 4;
    let base = a.approx;
    (first..first + count).map(move |r| Out { label: "approx", dev: base + r * pitch, bytes: v * 4, check })
}

fn norm_stats(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let (mut d2, mut w2, mut g2, mut dot, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g as f64, w as f64);
        // Matching sentinels contribute nothing to a norm. Keep judging the finite lanes.
        if !g.is_finite() || !w.is_finite() {
            if g != w && !(g.is_nan() && w.is_nan()) {
                return (f64::INFINITY, 0.0, f64::INFINITY);
            }
            continue;
        }
        d2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
        max_abs = max_abs.max((g - w).abs());
    }
    let rel = if w2 > 0.0 { (d2 / w2).sqrt() } else { d2.sqrt() };
    let cos = if w2 > 0.0 && g2 > 0.0 {
        dot / (w2.sqrt() * g2.sqrt())
    } else if d2 == 0.0 {
        1.0
    } else {
        0.0
    };
    (rel, cos, max_abs)
}

fn bf16_ord(b: u16) -> i32 {
    if b & 0x8000 != 0 {
        -((b & 0x7FFF) as i32)
    } else {
        b as i32
    }
}

/// The spacing of BF16 numbers at magnitude `v` (finite).
fn bf16_step(v: f32) -> f64 {
    let e = v.to_bits() >> 23 & 0xFF;
    (if e >= 8 { f32::from_bits((e - 7) << 23) } else { f32::from_bits(0x0001_0000) }) as f64
}

fn i32_slice(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The gap below which a discrete decision of the reference counts as a tie (CUDA_KERNELS.md §6.1).
pub const TIE_GAP: f32 = 1e-4;

/// How far the reference's routing of one row is from a different outcome: the smallest gap
/// between adjacent keys up to the selection boundary and, with pruning, between the cumulative
/// mass and its threshold and between adjacent selected weights.
fn router_margin(logits: &[f32], bias: &[f32], k: usize, prune: bool, min_k: usize, cum_mass: f32) -> f32 {
    let key: Vec<f32> = logits.iter().zip(bias).map(|(l, b)| sigmoid(*l) + b).collect();
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_by(|&a, &b| key[b].partial_cmp(&key[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut margin = f32::INFINITY;
    for r in 0..k.min(key.len().saturating_sub(1)) {
        margin = margin.min(key[order[r]] - key[order[r + 1]]);
    }
    if prune {
        let mut w: Vec<f32> = order[..k].iter().map(|&e| sigmoid(logits[e])).collect();
        let total: f32 = w.iter().sum();
        w.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let mut before = 0.0f32;
        for rank in 0..w.len() {
            if rank >= min_k {
                margin = margin.min((before / total - cum_mass).abs());
            }
            if rank + 1 < w.len() {
                margin = margin.min(w[rank] - w[rank + 1]);
            }
            before += w[rank];
        }
    }
    margin
}

/// The used part of a `Groups` record: `(experts, counts, tokens, slots, weights)`.
type GroupsParts = (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>);

fn groups_parts(bytes: &[u8], lay: GroupsLayout) -> Option<GroupsParts> {
    let at = |off: u64, n: usize| bytes.get(off as usize..off as usize + 4 * n);
    let size = i32_slice(at(0, 1)?)[0];
    if size < 0 || size as u32 > lay.limit {
        return None;
    }
    let size = size as usize;
    let experts = i32_slice(at(lay.expert_off(), size)?);
    let counts = i32_slice(at(lay.count_off(), size)?);
    let total: i64 = counts.iter().map(|&c| c as i64).sum();
    if counts.iter().any(|&c| c < 0) || total > lay.slots as i64 {
        return None;
    }
    let total = total as usize;
    Some((experts, counts, i32_slice(at(lay.token_off(), total)?), i32_slice(at(lay.slot_off(), total)?), f32_slice(at(lay.weight_off(), total)?)))
}

/// K09/K10 `out` and K11's `x_ln` as stored: §6.1 asks `rel ≤ 1e-5` of the mixer output, which
/// holds before the BF16 store (tests/gdp.rs checks it there, on the device's FP32 values).
const GDP_OUT: Check = Check::Stored { pre: 1e-5, ulp: 0 };

type Judged = (&'static str, OutStats, Option<String>);

impl ShadowBackend {
    pub fn new() -> Result<(ShadowBackend, ParityHandle), BackendError> {
        let cuda = CudaBackend::new_host_visible()?;
        let report = ParityHandle::default();
        Ok((ShadowBackend { cuda, refb: ReferenceBackend::new(), report: report.clone(), strict: false, every: 1 }, report))
    }

    fn mem(&self) -> &sparkplug_core::reference::Mem {
        self.refb.mem()
    }

    fn slot(&self, at: Dev) -> Result<SpkSlotView, BackendError> {
        Ok(SpkSlotView::from_bytes(&self.mem().read(at, SpkSlotView::BYTES)?))
    }

    fn ctl(&self, at: Dev) -> Result<SpkStepCtl, BackendError> {
        Ok(SpkStepCtl::from_bytes(&self.mem().read(at, SpkStepCtl::BYTES)?))
    }

    /// The rows a `row_sel` call writes: `(first row, count)`.
    fn rows(&self, rows: u32, row_sel: u32, ctl: Dev) -> Result<(u64, u64), BackendError> {
        if row_sel == SPK_ROWS_COMMIT {
            Ok((self.ctl(ctl)?.commit_row as u64, 1))
        } else {
            Ok((0, rows as u64))
        }
    }

    /// Where positions `[from, from + count)` of a slot lie in its arrays, as runs of records: one, or one for
    /// each page that its page table names for them.
    fn places(&self, sv: &SpkSlotView, from: u64, count: u64) -> Result<Vec<(u64, u64)>, BackendError> {
        if sv.page_table == 0 {
            return Ok(vec![(from, count)]);
        }
        let (page, end, mut at, mut runs) = (1u64 << SPK_KV_PAGE_SHIFT, from + count, from, vec![]);
        while at < end {
            let n = (page - at % page).min(end - at);
            let entry = self.mem().u32s(sv.page_table + at / page * 4, 1)?[0];
            if entry != SPK_KV_PAGE_UNMAPPED {
                runs.push((entry as u64 * page + at % page, n));
            }
            at += n;
        }
        Ok(runs)
    }

    /// Every range `call` writes, with its requirement (CUDA_KERNELS.md §6.1). `None`: the
    /// family has no parity description yet, which is an error once its kernel exists.
    fn outputs(&self, call: &KernelCall<'_>) -> Result<Option<Vec<Out>>, BackendError> {
        let mut o = vec![];
        if let Some(entries) = call.split_entries()? {
            for e in &entries {
                o.extend(self.outputs(&e.as_call())?.unwrap_or_default());
            }
            return Ok(Some(o));
        }
        match *call {
            KernelCall::EmbedGather(a) => {
                let row = a.d_model as u64 * 2;
                if a.streams != 0 {
                    o.push(Out { label: "streams", dev: a.streams, bytes: a.rows as u64 * 3 * row, check: Check::Exact });
                }
                if a.plain != 0 {
                    o.push(Out { label: "plain", dev: a.plain, bytes: a.rows as u64 * row, check: Check::Exact });
                }
            }
            KernelCall::ResidNorm(a) => {
                let row = a.d_model as u64 * 2;
                // §6.1: rel ≤ 1e-5 before the BF16 store, stored within 1 ulp.
                let norm = Check::Stored { pre: 1e-5, ulp: 1 };
                if a.ops == SPK_RN_TAP {
                    for r in 0..u64::from(a.rows) {
                        o.push(Out { label: "tap", dev: a.out_a + r * 3 * row, bytes: row, check: Check::Exact });
                    }
                } else if a.ops & SPK_RN_PLAIN != 0 {
                    // PAIR stores both norms side by side: rows of 2 · d.
                    let width = if a.ops & SPK_RN_PAIR != 0 { 2 * row } else { row };
                    o.push(Out { label: "out_a", dev: a.out_a, bytes: a.rows as u64 * width, check: norm });
                } else {
                    if a.ops & SPK_RN_WRITE != 0 {
                        o.push(Out { label: "streams", dev: a.streams, bytes: a.rows as u64 * 3 * row, check: norm });
                    }
                    if a.ops & SPK_RN_READ_A != 0 {
                        o.push(Out { label: "out_a", dev: a.out_a, bytes: a.rows as u64 * row, check: norm });
                    }
                    if a.ops & SPK_RN_READ_B != 0 {
                        o.push(Out { label: "out_b", dev: a.out_b, bytes: a.rows as u64 * row, check: norm });
                    }
                }
            }
            KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) => {
                let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
                let (elem, check) = match a.epilogue {
                    SPK_EPI_ADD_ROUNDED_BF16 => (2, Check::Exact),
                    SPK_EPI_F32 => (4, Check::F32 { rel: 2e-3, cos: 0.99999 }),
                    SPK_EPI_WHT64_HALF | SPK_EPI_HALF => (2, Check::F16 { rel: 2e-3, cos: 0.99999 }),
                    _ => (2, Check::Bf16 { rel: 2e-3, cos: 0.99999, ulp: 0 }),
                };
                let row = a.w.n as u64 * elem;
                o.push(Out { label: "y", dev: a.y + first * row, bytes: count * row, check });
            }
            KernelCall::RouterTopk(a) => {
                // Judged as a whole by `judge_router`; the checks here only size the ranges.
                let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
                let (e, k) = (a.gate.n as u64, a.top_k as u64);
                if a.logits != 0 {
                    o.push(Out { label: "logits", dev: a.logits + first * e * 4, bytes: count * e * 4, check: Check::F32 { rel: 1e-5, cos: 0.0 } });
                }
                o.push(Out { label: "ids", dev: a.ids + first * k * 4, bytes: count * k * 4, check: Check::Exact });
                o.push(Out { label: "weights", dev: a.weights + first * k * 4, bytes: count * k * 4, check: Check::F32 { rel: 1e-4, cos: 0.0 } });
                if a.groups != 0 {
                    o.push(Out { label: "groups", dev: a.groups, bytes: GroupsLayout::new(a.gate.n, a.rows, a.top_k).bytes(), check: Check::Opaque });
                }
                if a.ctl != 0 {
                    let entries = entry_count(a.rows, a.entry_rows)? as u64;
                    o.push(Out { label: "ctl", dev: a.ctl, bytes: entries * SpkStepCtl::BYTES as u64, check: Check::Exact });
                }
            }
            KernelCall::W25Decode(a) | KernelCall::W25Prefill(a) | KernelCall::Mxfp4Moe(a) => {
                let (nm, kl) = (a.experts.n as u64, a.experts.k as u64);
                let routes = a.rows as u64 * a.top_k as u64;
                if a.h != 0 && a.h_has_every_slot() {
                    o.push(Out { label: "h", dev: a.h, bytes: routes * nm * 2, check: Check::F16 { rel: 5e-3, cos: 0.0 } });
                }
                if a.y != 0 {
                    o.push(Out { label: "y", dev: a.y, bytes: routes * kl * 4, check: Check::F32 { rel: 5e-3, cos: 0.0 } });
                }
                if a.flags & 1 == 0 {
                    o.push(Out { label: "out", dev: a.out, bytes: a.rows as u64 * kl * 2, check: Check::Bf16 { rel: 5e-3, cos: 0.0, ulp: 0 } });
                }
            }
            KernelCall::HeadScreen(a) => {
                let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
                let v = a.head.n as u64;
                if a.ops & SPK_HEAD_FULL != 0 {
                    if a.logits != 0 {
                        o.push(Out { label: "logits", dev: a.logits + first * v * 4, bytes: count * v * 4, check: Check::F32 { rel: 2e-3, cos: 0.99999 } });
                    }
                    if a.ops & SPK_HEAD_ARGMAX != 0 {
                        for r in first..first + count {
                            o.push(Out { label: "argmax", dev: a.argmax_out + r * stride_or_4(a.argmax_stride), bytes: 4, check: Check::Exact });
                        }
                    }
                } else if a.reserved == SPK_M2_HEAD_DRAFT && a.ops & SPK_HEAD_ARGMAX != 0 {
                    if let Some((addr, j)) = a.draft_control()? {
                        let dev = addr + (std::mem::offset_of!(SpkStepCtl, draft_confidence) + 4 * j) as u64;
                        o.push(Out { label: "draft_confidence", dev, bytes: 4, check: Check::F32 { rel: 2e-3, cos: 0.0 } });
                        if a.ops & SPK_HEAD_DRAW != 0 {
                            let ctl = self.ctl(addr)?;
                            if Records::current(&ctl).is_some() {
                                let dev = addr + std::mem::offset_of!(SpkStepCtl, draft_gen) as u64;
                                o.push(Out { label: "draft_gen", dev, bytes: 4, check: Check::Exact });
                                // Draft zero starts the other generation. Replay must preserve both for redo.
                                let active = (ctl.draft_gen ^ u32::from(j == 0)) & 1;
                                for gen in 0..2 {
                                    let dev = ctl.draft_records + gen as u64 * GEN_BYTES as u64;
                                    let label = if gen == active { "draft_write" } else { "draft_saved" };
                                    o.push(Out { label, dev, bytes: GEN_BYTES as u64, check: Check::Opaque });
                                }
                            }
                        }
                    }
                    // The draft screen's pick (lever L1): the argmax of its candidates' exact logits.
                    for r in first..first + count {
                        o.push(Out { label: "argmax", dev: a.argmax_out + r * stride_or_4(a.argmax_stride), bytes: 4, check: Check::Exact });
                    }
                }
                if a.ops & (SPK_HEAD_SCREEN | SPK_HEAD_RESCORE) != 0 {
                    let cap = a.cap as u64;
                    if a.approx != 0 {
                        let check = Check::F32 { rel: 2e-3, cos: 0.99999 };
                        if a.reserved == SPK_M2_HEAD_DRAFT {
                            o.extend(draft_logits(a, first, count, check));
                        } else {
                            o.push(Out { label: "approx", dev: a.approx + first * v * 4, bytes: count * v * 4, check });
                        }
                    }
                    if a.ops & SPK_HEAD_RESCORE != 0 {
                        o.push(Out { label: "cand_ids", dev: a.cand_ids + first * cap * 4, bytes: count * cap * 4, check: Check::Exact });
                        o.push(Out {
                            label: "cand_logits",
                            dev: a.cand_logits + first * cap * 4,
                            bytes: count * cap * 4,
                            check: Check::F32 { rel: 2e-3, cos: 0.99999 },
                        });
                    }
                }
                if a.ctl != 0 {
                    o.push(Out { label: "ctl", dev: a.ctl, bytes: SpkStepCtl::BYTES as u64, check: Check::Exact });
                }
            }
            KernelCall::GdpDecode(a) => {
                let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
                o.push(Out { label: "out", dev: a.out, bytes: a.rows as u64 * g.o_dim() as u64 * 2, check: GDP_OUT });
                let sv = self.slot(a.slot)?;
                let ctl = self.ctl(a.ctl)?;
                // One step from the same state: the drift bound of §6.1 (1e-4 after 256 steps)
                // is checked free-running by tests/gdp.rs.
                let check = Check::F32 { rel: 1e-5, cos: 0.0 };
                for r in 0..a.rows.min(sv.ring_entries) {
                    let at = sv.ring + ((ctl.ring_base + 1 + r) % sv.ring_entries) as u64 * sv.recurrent_bytes + a.ring_offset;
                    if a.flags & SPK_GDP_FACTOR_COMMIT == 0 || ctl.stores_full(r) {
                        o.push(Out { label: "state", dev: at, bytes: g.recurrent_bytes(), check });
                    } else {
                        let factors = |hh: u64| Out { label: "factors", dev: at + hh * g.head_bytes(), bytes: g.factor_floats() * 4, check };
                        o.extend((0..g.heads as u64).map(factors));
                    }
                    o.push(Out { label: "conv_window", dev: at + g.recurrent_bytes(), bytes: g.conv_bytes(), check: Check::Exact });
                }
            }
            KernelCall::GdpPrefill(a) => {
                let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
                o.push(Out { label: "out", dev: a.out, bytes: a.rows as u64 * g.o_dim() as u64 * 2, check: GDP_OUT });
                let sv = self.slot(a.slot)?;
                let state = |o: &mut Vec<Out>, label: &'static str, at: u64| {
                    o.push(Out { label, dev: at, bytes: g.recurrent_bytes(), check: Check::F32 { rel: 1e-4, cos: 0.0 } });
                    o.push(Out { label: "conv_window", dev: at + g.recurrent_bytes(), bytes: g.conv_bytes(), check: Check::Exact });
                };
                if a.checkpoint_bitmap != 0 && a.checkpoint_out != 0 {
                    let bitmap = u128::from_le_bytes(self.mem().read(a.checkpoint_bitmap, 16)?.try_into().unwrap());
                    let first_grid = (a.start_position / 64 + 1) * 64;
                    let mut k = 0u64;
                    for bit in 0..128u64 {
                        if bitmap >> bit & 1 == 1 {
                            if first_grid + bit * 64 <= a.start_position + a.rows as u64 {
                                state(&mut o, "checkpoint", a.checkpoint_out + k * sv.recurrent_bytes + a.ring_offset);
                            }
                            k += 1;
                        }
                    }
                }
                state(&mut o, "state", sv.ring + a.ring_out as u64 * sv.recurrent_bytes + a.ring_offset);
            }
            KernelCall::DsaIndex(a) => {
                let sv = self.slot(a.slot)?;
                let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
                // From the control block, `start_position` is an offset (draft pass j: j − 1).
                let base = if a.from_ctl != 0 { self.ctl(a.ctl)?.position + a.start_position } else { a.start_position };
                let l = a.kv_layer as usize;
                if a.ops & SPK_DSA_EXTEND != 0 {
                    let (kvb, sel) = (kv_row_bytes(a.head_dim) as u64, (a.topk + SPK_DSA_EXTRA) as u64 * 4);
                    for (at, count) in self.places(&sv, base, 1)? {
                        o.push(Out { label: "kv_rows", dev: sv.kv_rows[l] + at * kvb, bytes: count * kvb, check: Check::Exact });
                    }
                    o.push(Out { label: "sel", dev: a.sel, bytes: sel, check: Check::Exact });
                }
                if a.ops & SPK_DSA_APPEND != 0 {
                    // State is bit-exact; x_ln is scratch whose LayerNorm sums are trees on the
                    // device (stored BF16, hence the same bound as the mixer outputs).
                    let (kvb, ikb, d) = (kv_row_bytes(a.head_dim) as u64, index_key_bytes(a.idx_dim) as u64, a.wk_wp.k as u64);
                    for (at, count) in self.places(&sv, base + first, count)? {
                        o.push(Out { label: "kv_rows", dev: sv.kv_rows[l] + at * kvb, bytes: count * kvb, check: Check::Exact });
                        o.push(Out { label: "index_keys", dev: sv.index_keys[l] + at * ikb, bytes: count * ikb, check: Check::Exact });
                    }
                    o.push(Out { label: "head_w", dev: a.head_w + first * a.idx_heads as u64 * 4, bytes: count * a.idx_heads as u64 * 4, check: Check::Exact });
                    o.push(Out { label: "x_ln", dev: a.x_ln + first * d * 2, bytes: count * d * 2, check: GDP_OUT });
                }
                if a.ops & SPK_DSA_TOPK != 0 {
                    // Scores are sums of exact products in the reference's order: the selection
                    // is identical, with no tie allowance.
                    o.push(Out { label: "sel", dev: a.sel + first * a.topk as u64 * 4, bytes: count * a.topk as u64 * 4, check: Check::Exact });
                }
            }
            KernelCall::SmqaAttend(a) => {
                let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
                let row = a.heads as u64 * a.head_dim as u64 * 2;
                o.push(Out { label: "out", dev: a.out + first * row, bytes: count * row, check: Check::Stored { pre: 1e-4, ulp: 0 } });
            }
            KernelCall::SampleVerify(a) => {
                o.push(Out { label: "sampled", dev: a.sampled, bytes: a.rows as u64 * 4, check: Check::Exact });
                o.push(Out { label: "ctl", dev: a.ctl, bytes: SpkStepCtl::BYTES as u64, check: Check::Exact });
            }
        }
        Ok(Some(o))
    }

    fn compare(&self, fam: &'static str, out: &Out, got: &[u8], want: &[u8]) -> (OutStats, Option<String>) {
        let mut st = OutStats { compared: 1, min_cos: 1.0, ..Default::default() };
        let mut fail = None;
        let float = |g: Vec<f32>, w: Vec<f32>, rel: f64, cos: f64, st: &mut OutStats| -> Option<String> {
            let (r, c, m) = norm_stats(&g, &w);
            st.max_rel = r;
            st.min_cos = c;
            st.max_abs = m;
            (!r.is_finite() || !c.is_finite() || r > rel || c < cos)
                .then(|| format!("{fam} {}: rel {r:.3e} (≤ {rel:.0e}), cos {c:.7} (≥ {cos}), max_abs {m:.3e} over {} values", out.label, g.len()))
        };
        match out.check {
            Check::Opaque => st.compared = 0,
            Check::Exact => {
                if got != want {
                    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
                    let first = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
                    st.max_abs = n as f64;
                    fail = Some(format!(
                        "{fam} {}: {n} of {} bytes differ, first at byte {first} (got {:#04x}, want {:#04x})",
                        out.label,
                        got.len(),
                        got[first],
                        want[first]
                    ));
                }
            }
            Check::Bf16 { rel, cos, ulp } => {
                fail = float(bf16_slice_to_f32(got), bf16_slice_to_f32(want), rel, cos, &mut st);
                let d = got
                    .chunks_exact(2)
                    .zip(want.chunks_exact(2))
                    .map(|(a, b)| (bf16_ord(u16::from_le_bytes([a[0], a[1]])) - bf16_ord(u16::from_le_bytes([b[0], b[1]]))).unsigned_abs())
                    .max()
                    .unwrap_or(0);
                st.max_ulp = d;
                if ulp > 0 && d > ulp && fail.is_none() {
                    fail = Some(format!("{fam} {}: a stored BF16 value is {d} steps from the reference (≤ {ulp})", out.label));
                }
            }
            Check::Stored { pre, ulp } => {
                let (g, w) = (bf16_slice_to_f32(got), bf16_slice_to_f32(want));
                let (r, c, m) = norm_stats(&g, &w);
                st.max_rel = r;
                st.min_cos = c;
                st.max_abs = m;
                let (mut excess, mut den, mut differ, mut steps) = (0.0f64, 0.0f64, 0u64, 0u32);
                for ((a, b), (ab, bb)) in g.iter().zip(&w).zip(got.chunks_exact(2).zip(want.chunks_exact(2))) {
                    let (ab, bb) = (u16::from_le_bytes([ab[0], ab[1]]), u16::from_le_bytes([bb[0], bb[1]]));
                    if !a.is_finite() || !b.is_finite() {
                        continue; // norm_stats checks the nonfinite pairs.
                    }
                    den += (*b as f64).powi(2);
                    if ab != bb {
                        differ += 1;
                        steps = steps.max((bf16_ord(ab) - bf16_ord(bb)).unsigned_abs());
                        excess += ((*a as f64 - *b as f64).abs() - bf16_step(a.abs().max(b.abs()))).max(0.0).powi(2);
                    }
                }
                st.max_ulp = steps;
                let excess = if den > 0.0 { (excess / den).sqrt() } else { excess.sqrt() };
                let allowed = ((1000.0 * pre * g.len() as f64).ceil() as u64).max(3);
                if !r.is_finite() {
                    fail = Some(format!("{fam} {}: nonfinite values disagree", out.label));
                } else if excess > pre {
                    fail = Some(format!(
                        "{fam} {}: beyond one BF16 step, rel {excess:.3e} (≤ {pre:.0e}); stored rel {r:.3e}, {differ} of {} values differ",
                        out.label,
                        g.len()
                    ));
                } else if differ > allowed {
                    fail = Some(format!(
                        "{fam} {}: {differ} of {} stored values differ (≤ {allowed} under rel {pre:.0e} before the store); stored rel {r:.3e}",
                        out.label,
                        g.len()
                    ));
                } else if ulp > 0 && steps > ulp {
                    fail = Some(format!("{fam} {}: a stored BF16 value is {steps} steps from the reference (≤ {ulp})", out.label));
                }
            }
            Check::F16 { rel, cos } => fail = float(f16_slice_to_f32(got), f16_slice_to_f32(want), rel, cos, &mut st),
            Check::F32 { rel, cos } => fail = float(f32_slice(got), f32_slice(want), rel, cos, &mut st),
        }
        if fail.is_some() {
            st.failed = 1;
        }
        (st, fail)
    }

    /// The reference clears unused record lanes while the device leaves their bytes alone.
    fn compare_draft(&self, j: usize, out: &Out, got: &[u8], want: &[u8]) -> (OutStats, Option<String>) {
        let start = HEADER_BYTES + j * DRAFT_BYTES;
        let n = u32::from_le_bytes(want[start + 4..start + 8].try_into().unwrap()) as usize;
        let ids = start..start + 8 + n * 4;
        let counts = |i| HEADER_BYTES + i * DRAFT_BYTES + 4;
        let bad_header = j == 0 && (got[..8] != want[..8] || (1..DRAFTS).map(counts).any(|p| got[p..p + 4] != want[p..p + 4]));
        if bad_header || n > KEEP || got[ids.clone()] != want[ids] {
            let stats = OutStats { compared: 1, failed: 1, ..Default::default() };
            return (stats, Some(format!("K13 draft {j}: position, token, count or ids differ")));
        }
        let weights = start + 8 + KEEP * 4;
        let span = weights..weights + n * 4;
        let values = Out { check: Check::F32 { rel: 2e-3, cos: 0.99999 }, ..*out };
        self.compare("K13", &values, &got[span.clone()], &want[span])
    }

    /// Compares every output of a launch. Families whose outputs are discrete decisions over
    /// computed scores are judged as a whole.
    fn judge(&self, call: &KernelCall<'_>, outs: &[Out], got: &[Vec<u8>], want: &[Vec<u8>]) -> Result<Vec<Judged>, BackendError> {
        let fam = call.family();
        match *call {
            KernelCall::RouterTopk(a) => self.judge_router(a, outs, got, want),
            KernelCall::W25Decode(a) | KernelCall::W25Prefill(a) | KernelCall::Mxfp4Moe(a) => self.judge_experts(fam, a, outs, got, want),
            _ => Ok(outs
                .iter()
                .zip(got)
                .zip(want)
                .map(|((o, g), w)| {
                    let (st, fail) = match (call, o.label) {
                        (KernelCall::HeadScreen(a), "draft_write") => self.compare_draft(a.draft_index as usize - 1, o, g, w),
                        _ => self.compare(fam, o, g, w),
                    };
                    (o.label, st, fail)
                })
                .collect()),
        }
    }

    /// K05: ids, grouping and the route count must be identical unless the reference's own
    /// decision for a differing row is within the tie gap; weights are compared as values on the
    /// rows whose ids agree, the grouping field by field.
    fn judge_router(&self, a: &SpkRouterArgs, outs: &[Out], got: &[Vec<u8>], want: &[Vec<u8>]) -> Result<Vec<Judged>, BackendError> {
        let fam = "K05";
        let find = |label: &str| outs.iter().position(|o| o.label == label);
        let (first, count) = self.rows(a.rows, a.row_sel, a.ctl)?;
        let (e, k) = (a.gate.n as usize, a.top_k as usize);
        let mut res: Vec<Judged> = vec![];
        let ref_logits = match find("logits") {
            Some(i) => {
                let (st, fail) = self.compare(fam, &outs[i], &got[i], &want[i]);
                res.push(("logits", st, fail));
                Some(f32_slice(&want[i]))
            }
            None if a.logits_in != 0 => Some(self.mem().f32s(a.logits_in + first * e as u64 * 4, count as usize * e)?),
            None => None,
        };
        let bias = self.mem().f32s(a.bias, e)?;
        let (ii, wi) = (find("ids").expect("ids"), find("weights").expect("weights"));
        let (gid, wid) = (i32_slice(&got[ii]), i32_slice(&want[ii]));
        let (gw, ww) = (f32_slice(&got[wi]), f32_slice(&want[wi]));
        let mut ids = OutStats { compared: 1, min_cos: 1.0, ..Default::default() };
        let mut hard = None;
        let (mut same_g, mut same_w) = (vec![], vec![]);
        for r in 0..count as usize {
            let span = r * k..(r + 1) * k;
            if gid[span.clone()] == wid[span.clone()] {
                same_g.extend_from_slice(&gw[span.clone()]);
                same_w.extend_from_slice(&ww[span]);
                continue;
            }
            let margin = ref_logits.as_ref().map(|l| router_margin(&l[r * e..(r + 1) * e], &bias, k, a.prune != 0, a.min_k as usize, a.cum_mass));
            match margin {
                Some(m) if m <= TIE_GAP => ids.near_ties += 1,
                _ => {
                    ids.failed = 1;
                    hard.get_or_insert(format!(
                        "{fam} ids: row {} selects {:?}, the reference {:?} (decision margin {:?})",
                        first as usize + r,
                        &gid[span.clone()],
                        &wid[span],
                        margin
                    ));
                }
            }
        }
        let differ = ids.near_ties > 0 || ids.failed > 0;
        res.push(("ids", ids, hard));
        let mut wst = OutStats { compared: 1, min_cos: 1.0, ..Default::default() };
        let (rel, cos, max_abs) = norm_stats(&same_g, &same_w);
        (wst.max_rel, wst.min_cos, wst.max_abs) = (rel, cos, max_abs);
        let wfail = (rel > 1e-4).then(|| format!("{fam} weights: rel {rel:.3e} (≤ 1e-4), max_abs {max_abs:.3e}"));
        wst.failed = wfail.is_some() as u64;
        res.push(("weights", wst, wfail));
        // With a differing row the grouping and the route count legitimately differ.
        if let Some(i) = find("groups") {
            let mut st = OutStats { compared: (!differ) as u64, min_cos: 1.0, ..Default::default() };
            let mut fail = None;
            if !differ {
                let lay = GroupsLayout::new(a.gate.n, a.rows, a.top_k);
                match (groups_parts(&got[i], lay), groups_parts(&want[i], lay)) {
                    (Some(g), Some(w)) => {
                        if (&g.0, &g.1, &g.2, &g.3) != (&w.0, &w.1, &w.2, &w.3) {
                            fail = Some(format!(
                                "{fam} groups: {} experts / {} routes, the reference {} / {} (or their order differs)",
                                g.0.len(),
                                g.2.len(),
                                w.0.len(),
                                w.2.len()
                            ));
                        } else {
                            let (rel, cos, max_abs) = norm_stats(&g.4, &w.4);
                            (st.max_rel, st.min_cos, st.max_abs) = (rel, cos, max_abs);
                            if rel > 1e-4 {
                                fail = Some(format!("{fam} groups: weights rel {rel:.3e} (≤ 1e-4)"));
                            }
                        }
                    }
                    (g, _) => fail = Some(format!("{fam} groups: malformed record ({})", if g.is_none() { "device" } else { "reference" })),
                }
            }
            st.failed = fail.is_some() as u64;
            res.push(("groups", st, fail));
        }
        if let Some(i) = find("ctl") {
            if differ {
                res.push(("ctl", OutStats { min_cos: 1.0, ..Default::default() }, None));
            } else {
                let (st, fail) = self.compare(fam, &outs[i], &got[i], &want[i]);
                res.push(("ctl", st, fail));
            }
        }
        Ok(res)
    }

    /// K06–K08: `h` holds one row per (row, slot) and only the routed ones are written, so it is
    /// compared on those and must be untouched elsewhere; `y` and `out` are whole tensors.
    fn judge_experts(&self, fam: &'static str, a: &SpkExpertArgs, outs: &[Out], got: &[Vec<u8>], want: &[Vec<u8>]) -> Result<Vec<Judged>, BackendError> {
        let mut res: Vec<Judged> = vec![];
        for ((o, g), w) in outs.iter().zip(got).zip(want) {
            if o.label != "h" {
                let (st, fail) = self.compare(fam, o, g, w);
                res.push((o.label, st, fail));
                continue;
            }
            let n_experts = (a.experts.bytes / a.experts.stride_bytes.max(1)) as u32;
            let lay = GroupsLayout::new(n_experts, a.rows, a.top_k);
            let Some(parts) = groups_parts(&self.mem().read(a.groups, lay.bytes() as usize)?, lay) else {
                res.push(("h", OutStats { compared: 1, failed: 1, min_cos: 1.0, ..Default::default() }, Some(format!("{fam} h: malformed Groups record"))));
                continue;
            };
            let row = a.experts.n as usize * 2;
            let mut routed = vec![false; (a.rows * a.top_k) as usize];
            let (mut gg, mut ww) = (vec![], vec![]);
            for (&t, &s) in parts.2.iter().zip(&parts.3) {
                let i = t as usize * a.top_k as usize + s as usize;
                routed[i] = true;
                gg.extend_from_slice(&g[i * row..(i + 1) * row]);
                ww.extend_from_slice(&w[i * row..(i + 1) * row]);
            }
            let (mut st, mut fail) = self.compare(fam, &Out { bytes: gg.len() as u64, ..*o }, &gg, &ww);
            let stray = routed.iter().enumerate().filter(|(i, r)| !**r && g[i * row..(i + 1) * row] != w[i * row..(i + 1) * row]).count();
            if stray > 0 && fail.is_none() {
                fail = Some(format!("{fam} h: {stray} rows without a route were written"));
                st.failed = 1;
            }
            res.push(("h", st, fail));
        }
        Ok(res)
    }

    fn record(&self, fam: &'static str, reference_only: bool, results: Vec<(&'static str, OutStats, Option<String>)>) -> Option<String> {
        let mut rep = self.report.0.lock().unwrap();
        let f = rep.families.entry(fam).or_default();
        f.launches += 1;
        if reference_only {
            f.reference_only += 1;
        }
        let mut first = None;
        let mut fails = vec![];
        for (label, st, fail) in results {
            let e = f.outputs.entry(label).or_insert_with(|| OutStats { min_cos: 1.0, ..Default::default() });
            e.compared += st.compared;
            e.failed += st.failed;
            e.max_rel = e.max_rel.max(st.max_rel);
            e.min_cos = e.min_cos.min(st.min_cos);
            e.max_abs = e.max_abs.max(st.max_abs);
            e.max_ulp = e.max_ulp.max(st.max_ulp);
            e.near_ties += st.near_ties;
            if let Some(msg) = fail {
                first.get_or_insert(msg.clone());
                fails.push(msg);
            }
        }
        rep.failed += fails.len() as u64;
        for msg in fails {
            if rep.failures.len() < 32 {
                rep.failures.push(msg);
            }
        }
        first
    }
}

impl Backend for ShadowBackend {
    fn caps(&self) -> &DeviceCaps {
        self.cuda.caps()
    }
    fn max_window_rows(&self) -> u32 {
        self.cuda.max_window_rows()
    }
    fn expert_ring(&self) -> Option<ExpertRing> {
        self.cuda.expert_ring()
    }
    /// The device's scratch; the reference computes a call of the path by the same arithmetic without any
    /// (`SpkLinearArgs::takes_fp8`), so the two are held to K04's bound as for every other call.
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<bool, BackendError> {
        self.cuda.prefill_fp8(scratch, bytes)
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let buf = self.cuda.alloc(bytes, class)?;
        if self.cuda.host_ptr(buf.dev, bytes.max(1)) != Some(buf.dev as *mut u8) {
            self.cuda.free(buf);
            return Err(BackendError::Unsupported("shadow parity needs host-visible memory at one address on both sides".into()));
        }
        self.refb.mem_mut().adopt(buf.dev, bytes.max(1), true);
        Ok(buf)
    }
    fn free(&mut self, buf: Buf) {
        self.refb.mem_mut().free(buf.dev);
        self.cuda.free(buf);
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.refb.pages_named(arrays, names);
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        let dev = self.cuda.adopt(region, read_only)?;
        if dev != region.addr {
            let _ = self.cuda.release(region);
            return Err(BackendError::Unsupported("shadow parity needs adopted memory at its host address".into()));
        }
        self.refb.adopt(region, read_only)
    }
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        self.refb.mem_mut().free(region.addr);
        self.cuda.release(region)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.cuda.copy(dst, src)
    }
    // Lanes go to the device; every launch here is followed by a sync of both streams, so the
    // reference's issue order is the device's.
    fn fork(&mut self) -> Result<(), BackendError> {
        self.cuda.fork()
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        self.cuda.lane(side)
    }
    fn join(&mut self) -> Result<(), BackendError> {
        self.cuda.join()
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let fam = call.family();
        self.cuda.sync()?;
        let outs = self.outputs(call)?;
        let read =
            |b: &ShadowBackend, outs: &[Out]| -> Result<Vec<Vec<u8>>, BackendError> { outs.iter().map(|o| b.mem().read(o.dev, o.bytes as usize)).collect() };
        let before = match &outs {
            Some(o) => Some(read(self, o)?),
            None => None,
        };
        match self.cuda.launch(call) {
            Err(BackendError::Unsupported(_)) => {
                self.refb.launch(call)?;
                self.record(fam, true, vec![]);
                return Ok(());
            }
            other => other?,
        }
        self.cuda.sync()?;
        let (Some(outs), Some(before)) = (outs, before) else {
            return Err(BackendError::Invalid(format!("{fam}: the CUDA kernel exists but the shadow backend has no parity description for it")));
        };
        let n = self.report.0.lock().unwrap().families.get(fam).map_or(0, |f| f.launches);
        if self.every > 1 && n % self.every != 0 {
            self.record(fam, false, vec![]);
            return Ok(());
        }
        let got = read(self, &outs)?;
        for (o, b) in outs.iter().zip(&before) {
            self.refb.mem_mut().write(o.dev, b)?;
        }
        let want = self.refb.launch(call).and_then(|_| read(self, &outs));
        for (o, g) in outs.iter().zip(&got) {
            self.refb.mem_mut().write(o.dev, g)?;
        }
        let results = self.judge(call, &outs, &got, &want?)?;
        match self.record(fam, false, results) {
            Some(msg) if self.strict => Err(BackendError::Device(format!("kernel parity: {msg}"))),
            _ => Ok(()),
        }
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("the shadow backend runs eagerly".into()))
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        Err(BackendError::Unsupported("the shadow backend runs eagerly".into()))
    }
    fn run_graph(&mut self, _g: GraphId) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("the shadow backend runs eagerly".into()))
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.cuda.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.cuda.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.cuda.read(src, out)
    }
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        self.cuda.device_info()
    }
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        self.cuda.host_ptr(dev, bytes)
    }
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        self.cuda.advise_read_mostly(dev, bytes)
    }
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        self.cuda.stream_read(dev, bytes)
    }
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        self.cuda.crc32c(dev, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_infinities_do_not_hide_mismatches() {
        let (backend, _) = ShadowBackend::new().unwrap();
        let half = Out { label: "y", dev: 0, bytes: 4, check: Check::F16 { rel: 2e-3, cos: 0.99999 } };
        let want = [0, 0x7c, 0, 0x3c]; // +inf, 1
        assert!(backend.compare("K03", &half, &want, &want).1.is_none());
        for got in [[0, 0x7c, 0, 0xc0], [0, 0xfc, 0, 0x3c], [0, 0x7e, 0, 0x3c]] {
            assert!(backend.compare("K03", &half, &got, &want).1.is_some(), "{got:?}");
        }
        let stored = Out { check: Check::Stored { pre: 1e-5, ulp: 0 }, ..half };
        let want = [0x80, 0x7f, 0x80, 0x3f]; // +inf, 1 in BF16
        assert!(backend.compare("K02", &stored, &[0x80, 0x7f, 0, 0xc0], &want).1.is_some());
        assert!(backend.compare("K02", &stored, &[0x80, 0xff, 0x80, 0x3f], &want).1.is_some());
    }

    #[test]
    fn shadow_checks_the_last_draft_logit_and_skips_scratch() {
        let (backend, _) = ShadowBackend::new().unwrap();
        let a = SpkHeadArgs {
            head: SpkWeight { n: 512, ..Default::default() },
            approx: 4,
            rows: 2,
            ops: SPK_HEAD_SCREEN,
            reserved: SPK_M2_HEAD_DRAFT,
            ..Default::default()
        };
        let call = KernelCall::HeadScreen(&a);
        let outs: Vec<_> = draft_logits(&a, 0, a.rows as u64, Check::F32 { rel: 2e-3, cos: 0.99999 }).collect();
        let pitch = (a.head.n + SPK_M2_SCREEN_BLOCKS) as usize;
        let mut data = vec![0.0f32; 2 * pitch];
        let ranges = |data: &[f32]| -> Vec<Vec<u8>> {
            outs.iter()
                .map(|o| {
                    let i = ((o.dev - a.approx) / 4) as usize;
                    data[i..i + o.bytes as usize / 4].iter().flat_map(|x| x.to_le_bytes()).collect()
                })
                .collect()
        };
        let want = ranges(&data);
        data[pitch + a.head.n as usize - 1] = 1.0;
        assert!(backend.judge(&call, &outs, &ranges(&data), &want).unwrap().iter().any(|r| r.2.is_some()));
        data.fill(0.0);
        data[a.head.n as usize..pitch].fill(f32::NEG_INFINITY);
        assert!(backend.judge(&call, &outs, &ranges(&data), &want).unwrap().iter().all(|r| r.2.is_none()));
    }
}

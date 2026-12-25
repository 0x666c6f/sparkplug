//! The kernels of a prefill pass over any number of rows: a row has the bits it has in a long pass, however few rows
//! are read with it. A pass holds what is left of a prompt, or of several, so how many rows it has is the neighbours'
//! doing; a request's tokens must not depend on that (invariant I8). NemoChonk-Nano's shapes.
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

mod common;
#[path = "common/rows.rs"]
mod rows;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

use common::rig_slots;
use sparkplug_core::backend::*;
use sparkplug_core::engine::{emitted_tokens, EngineConfig, GenerateRequest};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GroupsLayout};
use sparkplug_core::ids::RecipeId;
use sparkplug_core::layouts::{int4_stride, mxfp8_stride, ExpertGeom};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_slice, f32_to_bf16_bytes, f32_to_f16_bytes};
use sparkplug_core::state::CachePolicy;
use sparkplug_core::telemetry::SpanKind;
use sparkplug_core::testing::{InterposedBackend, OpenOnDrop};
use sparkplug_core::weights::TensorFormat;
use sparkplug_cuda::CudaBackend;
use sparkplug_format::fixture::wide;
use sparkplug_format::formats::{int4, mxfp8};

/// The long pass, and the rows of the short ones: around every place where a kernel could turn to another form.
const LONG: usize = 200;
const SHORT: [usize; 17] = [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 26, 32, 33, 48, 49, 96, 145];

/// Where a pass of `rows` rows begins in the long one.
fn first(rows: usize) -> usize {
    rows * 37 % (LONG - rows + 1)
}

fn put(b: &mut CudaBackend, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn room(b: &mut CudaBackend, bytes: usize) -> Dev {
    put(b, &vec![0u8; bytes], MemClass::Scratch)
}

fn read(b: &mut CudaBackend, at: Dev, bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    b.read(at, &mut v).unwrap();
    v
}

fn hash(i: u64) -> u64 {
    let mut x = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn noise(i: usize) -> f32 {
    (hash(i as u64) % 20001) as f32 / 10000.0 - 1.0
}

/// What differed, to be told at the end all at once.
#[derive(Default)]
struct Differences(Vec<String>);

impl Differences {
    /// Holds the rows of a short pass to those of the long one, as BF16 or as words of 4 bytes.
    fn hold(&mut self, what: &str, short: &[u8], long: &[u8], rows: usize, bf16: bool) {
        let bytes = short.len() / rows;
        let long = &long[first(rows) * bytes..][..short.len()];
        assert!(long.iter().any(|v| *v != 0), "{what}: all zero");
        if short == long {
            return;
        }
        let width = if bf16 { 2 } else { 4 };
        let values = short.chunks_exact(width).zip(long.chunks_exact(width)).filter(|(a, b)| a != b).count();
        let [s, l] = [short, long].map(|v| if bf16 { bf16_slice_to_f32(v) } else { f32_slice(v) });
        let (off, all) = s.iter().zip(&l).fold((0f64, 0f64), |(d, n), (a, b)| (d + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
        self.0.push(format!("{what}, {rows} rows: {values} of {} values, relative {:.1e}", short.len() / width, (off / all).sqrt()));
    }

    fn none(self) {
        assert!(self.0.is_empty(), "rows that depend on how many are read with them:\n{}", self.0.join("\n"));
    }
}

fn weight(b: &mut CudaBackend, format: TensorFormat, n: usize, k: usize) -> SpkWeight {
    let w: Vec<f32> = (0..n * k).map(|i| noise(i) * 0.05 * (1.0 + (i / k % 7) as f32)).collect();
    let (bytes, stride, sub_offsets, tile_rows) = match format {
        TensorFormat::Int4G32T16 => (int4::pack(&int4::quantize(&w, n, k)), int4_stride(k as u64), int4::sub_offsets(k as u64), 16),
        TensorFormat::Mxfp8T16 => (mxfp8::pack(&mxfp8::online(&w, n, k)), mxfp8_stride(k as u64), mxfp8::sub_offsets(k as u64), 16),
        _ => (f32_to_bf16_bytes(&w), 2 * k as u64, [0; 4], 1),
    };
    let (dev, bytes) = (put(b, &bytes, MemClass::Scratch), bytes.len() as u64);
    SpkWeight {
        dev,
        bytes,
        format: format as u16 as u32,
        n: n as u32,
        k: k as u32,
        group: 32,
        tile_rows,
        stride_bytes: stride,
        sub_offsets,
        ..Default::default()
    }
}

/// K04: every format, with the epilogues the trunk asks of it.
#[test]
fn linear_layers() {
    let (mut b, mut d) = (CudaBackend::new().unwrap(), Differences::default());
    for (format, n, k, epilogue, name) in [
        (TensorFormat::Int4G32T16, 4096usize, 3072usize, SPK_EPI_CLAMPED_RELU2_BF16, "INT4 relu2"),
        (TensorFormat::Int4G32T16, 3072, 1536, SPK_EPI_NONE, "INT4"),
        (TensorFormat::Int4G32T16, 768, 3072, SPK_EPI_WHT64_HALF, "INT4 wht64"),
        (TensorFormat::Mxfp8T16, 4608, 3072, SPK_EPI_NONE, "MXFP8"),
        (TensorFormat::Mxfp8T16, 3072, 768, SPK_EPI_ADD_BF16, "MXFP8 add"),
        (TensorFormat::Mxfp8T16, 768, 3072, SPK_EPI_HALF, "MXFP8 half"),
        (TensorFormat::RawBf16, 512, 3072, SPK_EPI_NONE, "BF16"),
    ] {
        let w = weight(&mut b, format, n, k);
        let x = f32_to_bf16_bytes(&(0..LONG * k).map(|i| noise(i + n) * if i % 97 == 3 { 40.0 } else { 1.0 }).collect::<Vec<_>>());
        let add = f32_to_bf16_bytes(&(0..LONG * n).map(|i| noise(i + 99) * 3.0).collect::<Vec<_>>());
        let (x, add, y) = (put(&mut b, &x, MemClass::Scratch), put(&mut b, &add, MemClass::Scratch), room(&mut b, LONG * n * 2));
        let mut run = |at: usize, rows: usize| {
            let (x, add) = (x + (at * k * 2) as u64, add + (at * n * 2) as u64);
            let a =
                SpkLinearArgs { w, x, y, add, epilogue, rows: rows as u32, row_sel: SPK_ROWS_ALL, wht_sign_mask: 0x9E37_79B9_7F4A_7C15, ..Default::default() };
            b.launch(&KernelCall::LinearPrefill(&a)).unwrap();
            read(&mut b, y, rows * n * 2)
        };
        let long = run(0, LONG);
        for rows in SHORT {
            d.hold(&format!("K04 {name} [{n}x{k}]"), &run(first(rows), rows), &long, rows, true);
        }
    }
    d.none();
}

/// K05: the logits of the gate, and the experts and weights chosen by them.
#[test]
fn the_router() {
    const E: usize = 512;
    const D: usize = 3072;
    const TOP_K: usize = 10;
    let (mut b, mut d) = (CudaBackend::new().unwrap(), Differences::default());
    let gate = weight(&mut b, TensorFormat::RawBf16, E, D);
    let bias: Vec<u8> = (0..E).flat_map(|i| (0.02 * noise(i + 5)).to_le_bytes()).collect();
    let x = f32_to_bf16_bytes(&(0..LONG * D).map(|i| noise(i + 77)).collect::<Vec<_>>());
    let (bias, x) = (put(&mut b, &bias, MemClass::Scratch), put(&mut b, &x, MemClass::Scratch));
    let [logits, ids, weights] = [E, TOP_K, TOP_K].map(|n| room(&mut b, LONG * n * 4));
    let groups = room(&mut b, GroupsLayout::new(E as u32, LONG as u32, TOP_K as u32).bytes() as usize);
    let mut run = |at: usize, rows: usize| {
        let a = SpkRouterArgs {
            gate,
            bias,
            x: x + (at * D * 2) as u64,
            logits,
            ids,
            weights,
            groups,
            routed_scale: 2.5,
            cum_mass: 0.9,
            top_k: TOP_K as u32,
            min_k: 6,
            prune: 1,
            rows: rows as u32,
            row_sel: SPK_ROWS_ALL,
            group_width: 16,
            ..Default::default()
        };
        b.launch(&KernelCall::RouterTopk(&a)).unwrap();
        [(logits, E), (ids, TOP_K), (weights, TOP_K)].map(|(at, n)| read(&mut b, at, rows * n * 4))
    };
    let long = run(0, LONG);
    for rows in SHORT {
        for ((short, long), what) in run(first(rows), rows).iter().zip(&long).zip(["logits", "ids", "weights"]) {
            d.hold(&format!("K05 {what}"), short, long, rows, false);
        }
    }
    d.none();
}

/// K07 and K08: the routed experts of a row and their sum, whichever rows share the experts.
#[test]
fn the_experts() {
    const N_MID: usize = 4096;
    const K_LAT: usize = 768;
    const EXPERTS: usize = 12;
    const TOP_K: usize = 10;
    let (mut b, mut d) = (CudaBackend::new().unwrap(), Differences::default());
    let geom = ExpertGeom { n_mid: N_MID, k_lat: K_LAT };
    let a = put(&mut b, &f32_to_f16_bytes(&(0..LONG * K_LAT).map(|i| noise(i + 313) * 2.0).collect::<Vec<_>>()), MemClass::Scratch);
    let norm = put(&mut b, &f32_to_bf16_bytes(&(0..K_LAT).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect::<Vec<_>>()), MemClass::Scratch);
    let (h, y, out) = (room(&mut b, LONG * TOP_K * N_MID * 2), room(&mut b, LONG * TOP_K * K_LAT * 4), room(&mut b, LONG * K_LAT * 2));
    // Seven routes a row, of slots 0 to 6: expert 3 has them all, the others a part.
    let routes = |t: usize| (0..7).map(move |s| (if s == 0 { 3 } else { (3 + s + t % 5) % EXPERTS }, s, 0.05 + 0.03 * s as f32 + 0.001 * t as f32));
    let lay = GroupsLayout::new(EXPERTS as u32, LONG as u32, TOP_K as u32);
    let groups = room(&mut b, lay.bytes() as usize);
    for w25 in [true, false] {
        let (sub_offsets, record) = if w25 { geom.w25_sub_offsets() } else { geom.mxfp4_sub_offsets() };
        let mut records: Vec<u8> = (0..EXPERTS as u64 * record / 8).flat_map(|i| hash(i).to_le_bytes()).collect();
        for rec in records.chunks_exact_mut(record as usize) {
            for (lo, hi) in [(sub_offsets[1], sub_offsets[2]), (sub_offsets[3], record)] {
                let scales = &mut rec[lo as usize..hi as usize];
                if w25 {
                    scales.chunks_exact_mut(2).enumerate().for_each(|(i, s)| s.copy_from_slice(&f32_to_f16_bytes(&[0.04 + 0.03 * noise(i)])));
                } else {
                    scales.iter_mut().for_each(|s| *s = 120 + *s % 4);
                }
            }
        }
        let experts = SpkWeight {
            dev: put(&mut b, &records, MemClass::Scratch),
            bytes: records.len() as u64,
            format: if w25 { TensorFormat::W25Q2 } else { TensorFormat::Mxfp4 } as u32,
            n: N_MID as u32,
            k: K_LAT as u32,
            stride_bytes: record,
            sub_offsets,
            aux: if w25 { 0x9E37_79B9_7F4A_7C15 } else { 0 },
            ..Default::default()
        };
        let mut run = |at: usize, rows: usize| {
            let lay = GroupsLayout::new(EXPERTS as u32, rows as u32, TOP_K as u32);
            let mut rec = vec![0u8; lay.bytes() as usize];
            let by_expert = |e: usize| (0..rows).flat_map(move |t| routes(at + t).filter(move |r| r.0 == e).map(move |r| (t, r.1, r.2)));
            let used: Vec<usize> = (0..EXPERTS).filter(|&e| by_expert(e).next().is_some()).collect();
            let all: Vec<(usize, usize, f32)> = used.iter().flat_map(|&e| by_expert(e)).collect();
            let mut fill = |off: u64, v: Vec<u32>| v.iter().enumerate().for_each(|(i, x)| rec[off as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes()));
            fill(0, vec![used.len() as u32]);
            fill(lay.expert_off(), used.iter().map(|&e| e as u32).collect());
            fill(lay.count_off(), used.iter().map(|&e| by_expert(e).count() as u32).collect());
            fill(lay.token_off(), all.iter().map(|r| r.0 as u32).collect());
            fill(lay.slot_off(), all.iter().map(|r| r.1 as u32).collect());
            fill(lay.weight_off(), all.iter().map(|r| r.2.to_bits()).collect());
            b.write(groups, &rec).unwrap();
            let a = SpkExpertArgs {
                experts,
                a: a + (at * K_LAT * 2) as u64,
                groups,
                h,
                y,
                out,
                latent_norm_weight: norm,
                eps: 1e-5,
                clamp: 16.0,
                rows: rows as u32,
                chunk_rows: rows as u32,
                top_k: TOP_K as u32,
                flags: if w25 { 0 } else { SPK_EXPERT_PREFILL },
            };
            b.launch(&if w25 { KernelCall::W25Prefill(&a) } else { KernelCall::Mxfp4Moe(&a) }).unwrap();
            read(&mut b, out, rows * K_LAT * 2)
        };
        let long = run(0, LONG);
        for rows in SHORT {
            d.hold(if w25 { "K07" } else { "K08" }, &run(first(rows), rows), &long, rows, true);
        }
    }
    d.none();
}

/// K11 and K12: the keys a prompt appends, the positions each row selects among those before it, and its attention over
/// them, for a prompt that is read in one pass or in two. K12 gets no `parts`, as in the model's prefill. The first
/// positions of the slot are random.
#[test]
fn the_attention() {
    const QH: usize = 16;
    const HD: usize = 256;
    const IH: usize = 4;
    const IDIM: usize = 128;
    const TOPK: usize = 2048;
    const D: usize = 3072;
    const BEFORE: usize = 2300;
    const CAPACITY: usize = 2300 + LONG;
    const KVB: usize = kv_row_bytes(HD as u32) as usize;
    const IKB: usize = index_key_bytes(IDIM as u32) as usize;
    let (mut b, mut d) = (CudaBackend::new().unwrap(), Differences::default());
    let records = |bytes: usize, codes: usize| -> Vec<u8> {
        let mut v: Vec<u8> = (0..(CAPACITY * bytes) as u64).map(|i| hash(i + 21) as u8).collect();
        for rec in v.chunks_exact_mut(bytes) {
            rec[..codes].iter_mut().filter(|c| **c & 0x7F == 0x7F).for_each(|c| *c ^= 1);
            rec[codes..].chunks_exact_mut(4).for_each(|s| s.copy_from_slice(&0.0078125f32.to_le_bytes()));
        }
        v
    };
    let (kv, keys) = (records(KVB, 2 * HD), records(IKB, IDIM));
    let bf = |b: &mut CudaBackend, n: usize, seed: usize, s: f32, bias: f32| {
        put(b, &f32_to_bf16_bytes(&(0..n).map(|i| bias + s * noise(i + seed)).collect::<Vec<_>>()), MemClass::Scratch)
    };
    let mut view = SpkSlotView { capacity_tokens: CAPACITY as u64, kv_layers: 1, ..Default::default() };
    (view.kv_rows[0], view.index_keys[0]) = (room(&mut b, kv.len()), room(&mut b, keys.len()));
    let idx = SpkDsaIndexArgs {
        qkv: bf(&mut b, LONG * (QH + 2) * HD, 1, 2.0, 0.0),
        x: bf(&mut b, LONG * D, 2, 1.0, 0.0),
        q_idx: bf(&mut b, LONG * IH * IDIM, 3, 1.0, 0.0),
        wk_wp: weight(&mut b, TensorFormat::RawBf16, IDIM + IH, D),
        q_norm: bf(&mut b, 2 * D, 7, 0.1, 0.5),
        k_norm: bf(&mut b, 2 * IDIM, 8, 0.1, 0.5),
        head_w: room(&mut b, LONG * IH * 4),
        x_ln: room(&mut b, LONG * D * 2),
        sel: room(&mut b, LONG * TOPK * 4),
        slot: put(&mut b, &view.to_bytes(), MemClass::Control),
        topk: TOPK as u32,
        row_sel: SPK_ROWS_ALL,
        q_heads: QH as u32,
        head_dim: HD as u32,
        idx_heads: IH as u32,
        idx_dim: IDIM as u32,
        scores: room(&mut b, SPK_STEP_ROWS as usize * CAPACITY * 4),
        scores_stride: CAPACITY as u32,
        scores_rows: SPK_STEP_ROWS,
        ..Default::default()
    };
    let att = SpkSmqaArgs {
        out: room(&mut b, LONG * QH * HD * 2),
        slot: idx.slot,
        heads: QH as u32,
        head_dim: HD as u32,
        topk: TOPK as u32,
        row_sel: SPK_ROWS_ALL,
        ..Default::default()
    };
    // The prompt in passes that begin at `starts`.
    let mut run = |starts: &[usize]| {
        b.write(view.kv_rows[0], &kv).unwrap();
        b.write(view.index_keys[0], &keys).unwrap();
        let marker = if starts.len() == 1 { -2i32 } else { -3 };
        b.write(idx.sel, &marker.to_le_bytes().repeat(LONG * TOPK)).unwrap();
        b.write(att.out, &(marker as i16).to_le_bytes().repeat(LONG * QH * HD)).unwrap();
        for (i, &at) in starts.iter().enumerate() {
            let rows = (starts.get(i + 1).copied().unwrap_or(LONG) - at) as u32;
            let row = |p: Dev, bytes: usize| p + (at * bytes) as u64;
            let (qkv, sel) = (row(idx.qkv, (QH + 2) * HD * 2), row(idx.sel, TOPK * 4));
            let (x, q_idx, head_w, x_ln) = (row(idx.x, D * 2), row(idx.q_idx, IH * IDIM * 2), row(idx.head_w, IH * 4), row(idx.x_ln, D * 2));
            let idx = SpkDsaIndexArgs { qkv, x, q_idx, head_w, x_ln, sel, start_position: (BEFORE + at) as u64, rows, ..idx };
            b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_APPEND, ..idx })).unwrap();
            b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..idx })).unwrap();
            b.launch(&KernelCall::SmqaAttend(&SpkSmqaArgs { qkv, sel, out: row(att.out, QH * HD * 2), rows, ..att })).unwrap();
        }
        let appended = |p: Dev, bytes: usize| (p + (BEFORE * bytes) as u64, bytes);
        [appended(view.kv_rows[0], KVB), appended(view.index_keys[0], IKB), (idx.sel, TOPK * 4), (att.out, QH * HD * 2)]
            .map(|(at, bytes)| read(&mut b, at, LONG * bytes))
    };
    let long = run(&[0]);
    for rows in SHORT {
        let at = first(rows);
        let mut starts = vec![0, at, at + rows];
        starts.dedup();
        starts.retain(|&s| s < LONG);
        let short = run(&starts);
        for (i, what) in ["KV rows", "indexer keys", "selection", "attention"].iter().enumerate() {
            let bytes = long[i].len() / LONG;
            let family = if i == 3 { "K12" } else { "K11" };
            d.hold(&format!("{family} {what}"), &short[i][at * bytes..(at + rows) * bytes], &long[i], rows, i == 3);
        }
    }
    d.none();
}

/// Two prompts read side by side, of which the second is cut and has a few rows left for a pass of its own: every
/// launch of both leaves, position by position, the bits it leaves for each prompt alone. All the kernels in the order of
/// the trunk, and the engine that packs the passes: a mix-up of two prompts' rows or states would show here as well.
#[test]
fn two_prompts_side_by_side() {
    let cfg = |rows: u32| EngineConfig { max_prefill_rows: rows, ..Default::default() };
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let bytes = wide::artifact(&wide::nemochonk(wide::BLOCKS), recipe, 7).unwrap();
        for left in [1u32, 5, 26] {
            let (seen, hook) = rows::watch(None);
            let waits = Arc::new(AtomicBool::new(false));
            let w = waits.clone();
            let backend = InterposedBackend::new(CudaBackend::new().unwrap()).after(hook).pause_on(Box::new(move |_| w.swap(false, SeqCst)));
            let gate = backend.gate.clone();
            // Alone each of them is one pass; together they are `left` rows too many for one.
            let r = rig_slots(Box::new(backend), &bytes, 3, cfg(599 + 499 - left));
            let _open = OpenOnDrop(gate.clone());
            let text = r.long_prompt(1000);
            let ask = |prompt: &[u32]| GenerateRequest { cache: CachePolicy::Bypass, ..GenerateRequest::greedy(prompt.to_vec(), 1) };
            let prompts = [ask(&text[..600]), ask(&text[411..911])];
            // Both are in the queue when the engine goes on.
            waits.store(true, SeqCst);
            let first = r.engine.submit(ask(&text[..1])).unwrap();
            gate.wait_paused();
            let together = prompts.each_ref().map(|p| r.engine.submit(p.clone()).unwrap());
            gate.release();
            first.collect_blocking();
            let together = together.map(|t| emitted_tokens(&t.collect_blocking()));
            let beside = rows::done(&seen);
            let passes: Vec<Vec<u32>> = beside.passes.iter().map(|p| p.iter().map(|s| s.2).collect()).collect();
            assert_eq!(passes, [vec![599, 499 - left], vec![left]]);
            for (i, p) in prompts.iter().enumerate() {
                let said = emitted_tokens(&r.run(p.clone()));
                let alone = rows::done(&seen);
                assert_eq!(alone.passes.len(), 1);
                let differ = rows::differences(&alone.prompts[0].1, &beside.prompts[i].1);
                let told: Vec<String> = differ.iter().take(8).map(|(at, what, rows)| format!("buffer {at}, {what}: positions {rows:?}")).collect();
                assert!(differ.is_empty(), "{recipe:?}, {left} rows left, prompt {i}: {} buffers differ, first\n{}", differ.len(), told.join("\n"));
                assert_eq!(said, together[i]);
            }
        }
    }
}

/// A pass that is cut between the blocks, with a step of a stream after each part (`layered_prefill_rows`): every launch
/// of it leaves the bits that it leaves for each prompt alone, in a pass of its own that is not cut.
#[test]
fn a_pass_in_parts_with_steps_between_them() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let bytes = wide::artifact(&wide::nemochonk("ME*EME"), recipe, 7).unwrap();
        let (seen, hook) = rows::watch(None);
        let (waits, steps) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (w, n) = (waits.clone(), steps.clone());
        let mut hook = hook;
        let after = Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
            n.fetch_add(matches!(call, KernelCall::EmbedGather(a) if a.ids == 0) as usize, SeqCst);
            hook(call, b)
        });
        let backend = InterposedBackend::new(CudaBackend::new().unwrap()).after(after).pause_on(Box::new(move |_| w.swap(false, SeqCst)));
        let gate = backend.gate.clone();
        // 1,098 rows in three parts.
        let cfg = EngineConfig { interleaved_prefill_rows: 400, layered_prefill_rows: 2_048, max_prefill_rows: 2_048, ..Default::default() };
        let r = rig_slots(Box::new(backend), &bytes, 3, cfg);
        let _open = OpenOnDrop(gate.clone());
        let text = r.long_prompt(1000);
        let ask = |prompt: &[u32], n: u32| GenerateRequest { cache: CachePolicy::Bypass, k: Some(0), ..GenerateRequest::greedy(prompt.to_vec(), n) };
        let prompts = [ask(&text[..600], 6), ask(&text[411..911], 6)];
        seen.lock().unwrap().cut = true;
        waits.store(true, SeqCst);
        let stream = r.engine.submit(GenerateRequest { ignore_eos: true, ..ask(&text[..1], 60) }).unwrap();
        gate.wait_paused();
        let together = prompts.each_ref().map(|p| r.engine.submit(p.clone()).unwrap());
        gate.release();
        let together = together.map(|t| emitted_tokens(&t.collect_blocking()));
        assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
        let beside = rows::done(&seen);
        let passes: Vec<Vec<u32>> = beside.passes.iter().map(|p| p.iter().map(|s| s.2).collect()).collect();
        assert_eq!(passes, [[599, 499]], "{recipe:?}");
        assert!(steps.load(SeqCst) >= 60);
        seen.lock().unwrap().cut = false;
        for (i, p) in prompts.iter().enumerate() {
            let said = emitted_tokens(&r.run(p.clone()));
            let alone = rows::done(&seen);
            let differ = rows::differences(&alone.prompts[0].1, &beside.prompts[i].1);
            let told: Vec<String> = differ.iter().take(8).map(|(at, what, rows)| format!("buffer {at}, {what}: positions {rows:?}")).collect();
            assert!(differ.is_empty(), "{recipe:?}, prompt {i}: {} buffers differ, first\n{}", differ.len(), told.join("\n"));
            assert_eq!(said, together[i], "{recipe:?}, prompt {i}");
        }
        let mut spans = vec![];
        r.engine.telemetry().ring.read_from(&mut 0, &mut spans);
        let parts = spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk && s.args[1] == 0).count();
        assert_eq!(parts, 4, "two of the three parts, with a span for each prompt");
    }
}

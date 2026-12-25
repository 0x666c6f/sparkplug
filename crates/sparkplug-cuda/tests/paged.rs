//! K11 and K12 on the device through a page table (ADR-017, stage 1). A table says where a position's rows
//! lie and nothing else, so one script of launches runs three times: on slots that have an arena each and no
//! table, on the same arenas through a table in order, and on a pool that all slots share, through shuffled
//! tables. Every row stored, read back in the order of the positions, the selection and K12's output are the
//! same bytes all three times.
//!
//! The scripts take a context over the top-k and over page boundaries: prefill passes, a window of a step
//! that begins two positions before a page ends, and step programs over three slots at once. The geometries
//! are the served model's (K12 on the tensor core, a scan span of a whole page), one with a head dimension
//! of two scale groups of which the second is short (the other K12), and one whose keys are so wide that a
//! page is two spans of the scan. Between them every instance of the scan runs.
//!
//! A page that is not mapped is the one thing a table adds: K11 stores nothing there and scores its positions
//! below every number, and K12 reads nothing there, as if they had not been selected. The reference backend
//! refuses such a call, so those tests hold the device to what a slot without a table computes.
//!
//! The last tests are engines on the tiny model: over slots that have a table each, and over one pool that all of
//! them share, with the prefix cache on.
//!
//! Needs a CUDA device (feature `cuda`).
#![cfg(feature = "cuda")]

mod common;

use std::sync::Arc;

use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{
    smqa_parts_floats, Backend, Dev, KernelCall, MemClass, SpkDsaIndexArgs, SpkSlotView, SpkSmqaArgs, SpkStepCtl, SpkWeight, SPK_DSA_APPEND, SPK_DSA_TOPK,
    SPK_KV_PAGE_SHIFT, SPK_KV_PAGE_UNMAPPED, SPK_ROWS_ALL,
};
use sparkplug_core::engine::{emitted_tokens, finish_reason, Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::state::{CachePolicy, KvPoolConfig, StatePool};
use sparkplug_core::testing::{PageOrder, PageTabledPool};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::TensorFormat;
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_cuda::CudaBackend;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_models::arch_with_window;

const PAGE: usize = 1 << SPK_KV_PAGE_SHIFT;
/// KV layers of a slot record: one table serves both.
const LAYERS: usize = 2;
/// What every KV array holds before the first launch, so that a byte no kernel wrote is known.
const FILL: u8 = 0xA5;
/// Rows the scores scratch holds: a step program's at most.
const SCORE_ROWS: u32 = 24;
/// Pages of the pool that no table names.
const SPARE_PAGES: usize = 3;

#[derive(Debug, Clone, Copy)]
struct Geo {
    name: &'static str,
    qh: u32,
    hd: u32,
    ih: u32,
    idim: u32,
    topk: u32,
    d: usize,
    /// Pages of a slot.
    pages: usize,
    /// Rows the scores scratch holds, and so the most that a launch scores together.
    score_rows: u32,
}

impl Geo {
    fn capacity(&self) -> usize {
        self.pages * PAGE
    }
    fn kvb(&self) -> usize {
        kv_row_bytes(self.hd) as usize
    }
    fn ikb(&self) -> usize {
        index_key_bytes(self.idim) as usize
    }
    fn qkv_w(&self) -> usize {
        ((self.qh + 2) * self.hd) as usize
    }
    fn attn_row(&self) -> usize {
        (self.qh * self.hd) as usize * 2
    }
}

/// NemoChonk-Nano's: K12 on the tensor core, a scan span of 256 positions, a top-k of 2,048.
const NANO: Geo = Geo { name: "nano", qh: 16, hd: 256, ih: 4, idim: 128, topk: 2048, d: 3072, pages: 12, score_rows: SCORE_ROWS };
/// The same with room for the groups of a prefill pass: from 32 rows on, K11 scores them with another kernel, one page an item.
const PASS: Geo = Geo { name: "nano, a prefill pass", score_rows: 64, ..NANO };
/// A head dimension of two scale groups, the second of 32: K12 without the tensor core. A top-k of more than a
/// page, so that rows which see everything read across a page boundary too.
const SHORT: Geo = Geo { name: "short groups", qh: 3, hd: 160, ih: 2, idim: 16, topk: 300, d: 64, pages: 6, score_rows: SCORE_ROWS };
/// Keys of 164 bytes: the scan takes 128 positions at a time, two items a page.
const WIDE: Geo = Geo { name: "wide keys", qh: 2, hd: 64, ih: 2, idim: 160, topk: 200, d: 128, pages: 4, score_rows: SCORE_ROWS };

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// An arena a slot, no table: what every slot is today.
    Flat,
    /// The same arenas, each through a table that names its pages in order.
    InOrder,
    /// One pool for all slots, each slot's pages scattered over it.
    Shuffled,
}

fn put<B: Backend>(b: &mut B, bytes: &[u8], class: MemClass) -> Dev {
    let buf = b.alloc(bytes.len().max(16) as u64, class).unwrap();
    b.write(buf.dev, bytes).unwrap();
    buf.dev
}

fn read<B: Backend>(b: &mut B, at: Dev, n: usize) -> Vec<u8> {
    b.sync().unwrap();
    let mut v = vec![0u8; n];
    b.read(at, &mut v).unwrap();
    v
}

/// SplitMix64: the tables and the inputs are functions of their seeds.
fn mix(x: u64) -> u64 {
    let z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn noise(i: usize, scale: f32) -> f32 {
    (mix(i as u64) % 2001) as f32 / 1000.0 * scale - scale
}

fn shuffled(n: usize, seed: u64) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        v.swap(i, (mix(seed ^ ((i as u64) << 20)) % (i as u64 + 1)) as usize);
    }
    v
}

/// The memory of a run: the KV arrays in one of the three layouts, and the buffers of every row of the script.
/// Row `r` of KV layer `l` has its inputs and outputs at index `l · rows + r`.
struct Rig<'a, B: Backend> {
    b: &'a mut B,
    g: Geo,
    rows: usize,
    /// KV layers of a slot record: `LAYERS`, or one where only the time is asked.
    layers: usize,
    /// Per slot and layer: the arrays its record names.
    kv: Vec<[Dev; LAYERS]>,
    keys: Vec<[Dev; LAYERS]>,
    /// Per slot: its page table, `None` without one.
    tables: Vec<Option<Vec<u32>>>,
    /// Where the tables are on the device, `stride` entries a slot.
    table_dev: Dev,
    stride: usize,
    /// Pages of an array a record names: a slot's own, or the pool's.
    array_pages: usize,
    /// One pool for all slots.
    pooled: bool,
    /// `SpkSlotView[slots]`, then room for the records of a step program's entries.
    records: Dev,
    work_records: Dev,
    ctls: Dev,
    qkv: Dev,
    x: Dev,
    q_idx: Dev,
    wk_wp: SpkWeight,
    q_norm: Dev,
    k_norm: Dev,
    head_w: Dev,
    x_ln: Dev,
    sel: Dev,
    scores: Dev,
    attn: Dev,
    attn_split: Dev,
    parts: Dev,
    parts_floats: u32,
}

impl<'a, B: Backend> Rig<'a, B> {
    fn new(b: &'a mut B, g: Geo, layout: Layout, slots: usize, rows: usize, seed: u64) -> Self {
        Self::with_layers(b, g, layout, slots, rows, seed, LAYERS)
    }

    fn with_layers(b: &'a mut B, g: Geo, layout: Layout, slots: usize, rows: usize, seed: u64, layers: usize) -> Self {
        let bf = |b: &mut B, v: Vec<f32>| put(b, &f32_to_bf16_bytes(&v), MemClass::Scratch);
        let all = LAYERS * rows;
        let d = g.d;
        let qkv = bf(b, (0..all * g.qkv_w()).map(|i| noise(i, 4.0)).collect());
        // The mixer inputs repeat with period 61, so indexer scores tie and the threshold falls inside a tie.
        let x = bf(b, (0..all * d).map(|i| noise((i / d % 61) * d + i % d + 7, 2.0)).collect());
        let q_idx = bf(b, (0..all * (g.ih * g.idim) as usize).map(|i| noise(i + 3, 2.0)).collect());
        let wk_wp_bytes = f32_to_bf16_bytes(&(0..(g.idim + g.ih) as usize * d).map(|i| noise(i + 5, 0.2)).collect::<Vec<_>>());
        let wk_wp_dev = put(b, &wk_wp_bytes, MemClass::Scratch);
        let wk_wp = SpkWeight {
            dev: wk_wp_dev,
            bytes: wk_wp_bytes.len() as u64,
            format: TensorFormat::RawBf16 as u32,
            n: g.idim + g.ih,
            k: d as u32,
            ..Default::default()
        };
        let q_norm = bf(b, (0..2 * d).map(|i| if i < d { 1.0 + noise(i, 0.2) } else { noise(i, 0.1) }).collect());
        let idim = g.idim as usize;
        let k_norm = bf(b, (0..2 * idim).map(|i| if i < idim { 1.0 + noise(i + 1, 0.2) } else { noise(i + 1, 0.1) }).collect());

        // The KV arrays. A table has an entry for each of the slot's pages, and its stride is whole lines.
        let stride = g.pages.next_multiple_of(32);
        let array_pages = if layout == Layout::Shuffled { slots * g.pages + SPARE_PAGES } else { g.pages };
        let array = |b: &mut B, width: usize| put(b, &vec![FILL; array_pages * PAGE * width], MemClass::State);
        let (mut kv, mut keys, mut tables) = (vec![], vec![], vec![]);
        // A layer the record does not have has no array.
        let arrays = |b: &mut B, width: usize| -> [Dev; LAYERS] { std::array::from_fn(|l| if l < layers { array(b, width) } else { 0 }) };
        let pool: Option<([Dev; LAYERS], [Dev; LAYERS])> = (layout == Layout::Shuffled).then(|| (arrays(b, g.kvb()), arrays(b, g.ikb())));
        let scattered = shuffled(array_pages, seed);
        for s in 0..slots {
            match (layout, pool) {
                (Layout::Shuffled, Some((rows, key))) => {
                    kv.push(rows);
                    keys.push(key);
                    tables.push(Some(scattered[s * g.pages..(s + 1) * g.pages].to_vec()));
                }
                _ => {
                    kv.push(arrays(b, g.kvb()));
                    keys.push(arrays(b, g.ikb()));
                    tables.push((layout == Layout::InOrder).then(|| (0..g.pages as u32).collect()));
                }
            }
        }
        let table_dev = put(b, &vec![0xFF; slots * stride * 4], MemClass::Control);
        let records = put(b, &vec![0u8; slots * SpkSlotView::BYTES], MemClass::Control);
        let work_records = put(b, &vec![0u8; slots * SpkSlotView::BYTES], MemClass::Control);
        let ctls = put(b, &vec![0u8; slots * SpkStepCtl::BYTES], MemClass::Control);
        let topk = g.topk as usize;
        // Every row of a step program over as many blocks as it has chunks.
        let parts_floats = smqa_parts_floats(SCORE_ROWS, g.topk.div_ceil(32), g.qh, g.hd) as u32;
        let mut rig = Rig {
            g,
            rows,
            layers,
            kv,
            keys,
            tables,
            table_dev,
            stride,
            array_pages,
            pooled: layout == Layout::Shuffled,
            records,
            work_records,
            ctls,
            qkv,
            x,
            q_idx,
            wk_wp,
            q_norm,
            k_norm,
            head_w: put(b, &vec![0u8; all * g.ih as usize * 4], MemClass::Scratch),
            x_ln: put(b, &vec![0u8; all * d * 2], MemClass::Scratch),
            sel: put(b, &vec![0u8; all * topk * 4], MemClass::Scratch),
            scores: put(b, &vec![0u8; g.score_rows as usize * g.capacity() * 4], MemClass::Scratch),
            attn: put(b, &vec![0u8; all * g.attn_row()], MemClass::Scratch),
            attn_split: put(b, &vec![0u8; all * g.attn_row()], MemClass::Scratch),
            parts: put(b, &vec![0u8; parts_floats as usize * 4], MemClass::Scratch),
            parts_floats,
            b,
        };
        (0..slots).for_each(|s| rig.write_slot(s));
        rig
    }

    /// The record of slot `s`, and its table, as they are on the device.
    fn view(&self, s: usize) -> SpkSlotView {
        let mut v = SpkSlotView { capacity_tokens: self.g.capacity() as u64, kv_layers: self.layers as u32, ..Default::default() };
        v.kv_rows[..LAYERS].copy_from_slice(&self.kv[s]);
        v.index_keys[..LAYERS].copy_from_slice(&self.keys[s]);
        if self.tables[s].is_some() {
            v.page_table = self.table_dev + (s * self.stride * 4) as u64;
        }
        v
    }

    fn write_slot(&mut self, s: usize) {
        let view = self.view(s);
        if let Some(table) = &self.tables[s] {
            let bytes: Vec<u8> = table.iter().flat_map(|e| e.to_le_bytes()).collect();
            self.b.write(view.page_table, &bytes).unwrap();
        }
        self.b.write(self.records + (s * SpkSlotView::BYTES) as u64, &view.to_bytes()).unwrap();
    }

    /// Takes page `page` of slot `s` out of its table.
    fn unmap(&mut self, s: usize, page: usize) {
        self.tables[s].as_mut().expect("a slot with a table")[page] = SPK_KV_PAGE_UNMAPPED;
        self.write_slot(s);
    }

    /// K11 for `n` rows from index `first`, of `layer`.
    fn index(&self, layer: usize, first: usize, n: usize) -> SpkDsaIndexArgs {
        let (g, r) = (&self.g, (layer * self.rows + first) as u64);
        SpkDsaIndexArgs {
            qkv: self.qkv + r * g.qkv_w() as u64 * 2,
            x: self.x + r * g.d as u64 * 2,
            q_idx: self.q_idx + r * (g.ih * g.idim) as u64 * 2,
            wk_wp: self.wk_wp,
            q_norm: self.q_norm,
            k_norm: self.k_norm,
            head_w: self.head_w + r * g.ih as u64 * 4,
            x_ln: self.x_ln + r * g.d as u64 * 2,
            sel: self.sel + r * g.topk as u64 * 4,
            rows: n as u32,
            kv_layer: layer as u32,
            topk: g.topk,
            row_sel: SPK_ROWS_ALL,
            q_heads: g.qh,
            head_dim: g.hd,
            idx_heads: g.ih,
            idx_dim: g.idim,
            scores: self.scores,
            scores_stride: g.capacity() as u32,
            scores_rows: g.score_rows,
            ..Default::default()
        }
    }

    /// K12 for `n` rows from index `first`, of `layer`: one block a row, and split over blocks.
    fn attend(&mut self, layer: usize, first: usize, n: usize, slot: Dev, ctl: Dev, entry_rows: u32) {
        let (g, r) = (self.g, (layer * self.rows + first) as u64);
        let att = SpkSmqaArgs {
            qkv: self.qkv + r * g.qkv_w() as u64 * 2,
            sel: self.sel + r * g.topk as u64 * 4,
            out: self.attn + r * g.attn_row() as u64,
            ctl,
            slot,
            rows: n as u32,
            kv_layer: layer as u32,
            heads: g.qh,
            head_dim: g.hd,
            topk: g.topk,
            row_sel: SPK_ROWS_ALL,
            entry_rows,
            ..Default::default()
        };
        self.b.launch(&KernelCall::SmqaAttend(&att)).unwrap();
        let split = SpkSmqaArgs { out: self.attn_split + r * g.attn_row() as u64, parts: self.parts, parts_floats: self.parts_floats, ..att };
        self.b.launch(&KernelCall::SmqaAttend(&split)).unwrap();
    }

    /// A prefill pass: rows `[first, first + n)` are positions `[pos, pos + n)` of `slot`, in both layers.
    /// K12 runs for the rows at `attend`, which are indices like `first`.
    fn fill(&mut self, slot: usize, first: usize, n: usize, pos: u64, attend: &[usize]) {
        let record = self.records + (slot * SpkSlotView::BYTES) as u64;
        for layer in 0..self.layers {
            let idx = SpkDsaIndexArgs { slot: record, start_position: pos, ops: SPK_DSA_APPEND, ..self.index(layer, first, n) };
            self.b.launch(&KernelCall::DsaIndex(&idx)).unwrap();
            self.b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..idx })).unwrap();
            for &r in attend {
                assert!((first..first + n).contains(&r));
                self.attend(layer, r, 1, record, 0, 0);
            }
        }
    }

    /// One step program: entry `e` is `window` rows of slot `entries[e].0` from position `entries[e].1`, its
    /// rows at index `first + e · window`. Appends, selects and attends, in both layers.
    fn step(&mut self, entries: &[(usize, u64)], first: usize, window: usize) {
        let (rows, entry_rows) = self.stage(entries, window);
        for layer in 0..self.layers {
            let idx =
                SpkDsaIndexArgs { ctl: self.ctls, slot: self.work_records, from_ctl: 1, ops: SPK_DSA_APPEND, entry_rows, ..self.index(layer, first, rows) };
            self.b.launch(&KernelCall::DsaIndex(&idx)).unwrap();
            self.b.launch(&KernelCall::DsaIndex(&SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..idx })).unwrap();
            self.attend(layer, first, rows, self.work_records, self.ctls, entry_rows);
        }
    }

    /// The control blocks and the working slot records of a step program over `entries`: its rows, and its
    /// `entry_rows`. As the engine does, one entry is a call without `entry_rows`.
    fn stage(&mut self, entries: &[(usize, u64)], window: usize) -> (usize, u32) {
        for (e, &(slot, position)) in entries.iter().enumerate() {
            let ctl = SpkStepCtl { position, slot_id: slot as u32, rows: window as u32, ..Default::default() };
            self.b.write(self.ctls + (e * SpkStepCtl::BYTES) as u64, &ctl.to_bytes()).unwrap();
            let view = self.view(slot);
            self.b.write(self.work_records + (e * SpkSlotView::BYTES) as u64, &view.to_bytes()).unwrap();
        }
        (entries.len() * window, if entries.len() > 1 { window as u32 } else { 0 })
    }

    /// Writes `kv` and `keys`, the records of positions `[0, n)`, into layer 0 of slot `s`: where its table says.
    fn store(&mut self, s: usize, kv: &[u8], keys: &[u8]) {
        let table = self.tables[s].clone();
        for (array, width, bytes) in [(self.kv[s][0], self.g.kvb(), kv), (self.keys[s][0], self.g.ikb(), keys)] {
            match &table {
                None => self.b.write(array, bytes).unwrap(),
                Some(table) => {
                    for (page, records) in bytes.chunks(PAGE * width).enumerate() {
                        self.b.write(array + (table[page] as usize * PAGE * width) as u64, records).unwrap();
                    }
                }
            }
        }
    }

    /// The records of an array of `width` bytes each, for every position of slot `s`, in the order of the
    /// positions. A page that is not mapped reads as what no kernel wrote.
    fn in_order(&mut self, s: usize, array: Dev, width: usize) -> Vec<u8> {
        let table = self.tables[s].clone();
        match table {
            None => read(self.b, array, self.g.capacity() * width),
            Some(table) => {
                let mut all = Vec::with_capacity(self.g.capacity() * width);
                for page in table {
                    match page {
                        SPK_KV_PAGE_UNMAPPED => all.extend(std::iter::repeat_n(FILL, PAGE * width)),
                        page => all.extend(read(self.b, array + (page as usize * PAGE * width) as u64, PAGE * width)),
                    }
                }
                all
            }
        }
    }

    /// Whether every page of the pool that no table names still holds what it held before the first launch.
    /// Slots that have an arena each have no such page.
    fn spare_pages_untouched(&mut self) -> bool {
        if !self.pooled {
            return true;
        }
        let named: Vec<u32> = self.tables.iter().flatten().flatten().copied().collect();
        let (g, pages) = (self.g, self.array_pages);
        let mut clean = true;
        for layer in 0..self.layers {
            for (array, width) in [(self.kv[0][layer], g.kvb()), (self.keys[0][layer], g.ikb())] {
                let bytes = read(self.b, array, pages * PAGE * width);
                clean &=
                    (0..pages).filter(|p| !named.contains(&(*p as u32))).all(|p| bytes[p * PAGE * width..(p + 1) * PAGE * width].iter().all(|&v| v == FILL));
            }
        }
        clean
    }

    /// Everything the script stored and computed.
    fn outcome(&mut self) -> Outcome {
        let (g, all) = (self.g, LAYERS * self.rows);
        let mut out = Outcome::default();
        for s in 0..self.kv.len() {
            for layer in 0..self.layers {
                let (kv, keys) = (self.kv[s][layer], self.keys[s][layer]);
                out.kv_rows.push(self.in_order(s, kv, g.kvb()));
                out.index_keys.push(self.in_order(s, keys, g.ikb()));
            }
        }
        out.head_w = read(self.b, self.head_w, all * g.ih as usize * 4);
        out.x_ln = read(self.b, self.x_ln, all * g.d * 2);
        out.sel = read(self.b, self.sel, all * g.topk as usize * 4);
        out.attn = read(self.b, self.attn, all * g.attn_row());
        out.attn_split = read(self.b, self.attn_split, all * g.attn_row());
        out
    }
}

#[derive(Default, PartialEq)]
struct Outcome {
    /// Per slot and layer, every position of the slot.
    kv_rows: Vec<Vec<u8>>,
    index_keys: Vec<Vec<u8>>,
    head_w: Vec<u8>,
    x_ln: Vec<u8>,
    sel: Vec<u8>,
    attn: Vec<u8>,
    attn_split: Vec<u8>,
}

impl Outcome {
    fn sel(&self, g: &Geo, rows: usize, layer: usize, r: usize) -> Vec<i32> {
        let (k, at) = (g.topk as usize, layer * rows + r);
        self.sel[at * k * 4..(at + 1) * k * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn attn(&self, g: &Geo, rows: usize, layer: usize, r: usize) -> &[u8] {
        let at = layer * rows + r;
        &self.attn[at * g.attn_row()..(at + 1) * g.attn_row()]
    }
    fn attn_split(&self, g: &Geo, rows: usize, layer: usize, r: usize) -> &[u8] {
        let at = layer * rows + r;
        &self.attn_split[at * g.attn_row()..(at + 1) * g.attn_row()]
    }
}

/// Which bytes of two outcomes differ, by name: an assertion on megabytes would print them.
fn differing(a: &Outcome, b: &Outcome) -> Vec<String> {
    let mut what = vec![];
    let mut check = |name: String, x: &[u8], y: &[u8]| {
        if x != y {
            let first = x.iter().zip(y).position(|(p, q)| p != q).unwrap_or(x.len().min(y.len()));
            what.push(format!("{name} (first at byte {first} of {})", x.len()));
        }
    };
    for (i, (x, y)) in a.kv_rows.iter().zip(&b.kv_rows).enumerate() {
        check(format!("KV rows of slot {} layer {}", i / LAYERS, i % LAYERS), x, y);
    }
    for (i, (x, y)) in a.index_keys.iter().zip(&b.index_keys).enumerate() {
        check(format!("indexer keys of slot {} layer {}", i / LAYERS, i % LAYERS), x, y);
    }
    check("head weights".into(), &a.head_w, &b.head_w);
    check("x_ln".into(), &a.x_ln, &b.x_ln);
    check("sel".into(), &a.sel, &b.sel);
    check("K12's output".into(), &a.attn, &b.attn);
    check("K12's output, split over blocks".into(), &a.attn_split, &b.attn_split);
    what
}

/// Where the first script's prefill ends: two positions before a page does, and past the top-k.
fn prefill_end(g: &Geo) -> usize {
    (g.topk as usize + 2).next_multiple_of(PAGE) + PAGE - 2
}

/// One slot: a prefill in two passes, then steps of a window that crosses a page boundary.
const WINDOW: usize = 4;
fn one_slot_rows(g: &Geo) -> usize {
    prefill_end(g) + 2 * WINDOW
}
/// The rows of the prefill that K12 runs for: positions that see less than the top-k, on both sides of the
/// first page boundary and of the top-k, and the last ones.
fn attended(g: &Geo) -> Vec<usize> {
    let (k, n) = (g.topk as usize, prefill_end(g));
    let mut rows = vec![0, 1, 31, 32, 100, PAGE - 1, PAGE, PAGE + 1, k - 2, k - 1, k, k + 1, n - 2, n - 1];
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn one_slot<B: Backend>(b: &mut B, g: Geo, layout: Layout) -> (Outcome, bool) {
    let (n, rows) = (prefill_end(&g), one_slot_rows(&g));
    let mut rig = Rig::new(b, g, layout, 1, rows, 11);
    // A first pass that ends inside a page, and the rest.
    let cut = PAGE + 77;
    let watch = attended(&g);
    let (early, late): (Vec<usize>, Vec<usize>) = watch.into_iter().partition(|&r| r < cut);
    rig.fill(0, 0, cut, 0, &early);
    rig.fill(0, cut, n - cut, cut as u64, &late);
    // Two steps: the first writes the last two positions of a page and the first two of the next. Drafts
    // that are refused are a shorter length: the second step writes over the last three rows of the first.
    rig.step(&[(0, n as u64)], n, WINDOW);
    rig.step(&[(0, n as u64 + 1)], n + WINDOW, WINDOW);
    let clean = rig.spare_pages_untouched();
    (rig.outcome(), clean)
}

#[test]
fn a_slot_through_a_table_stores_selects_and_attends_as_without_one() {
    for g in [NANO, PASS, SHORT, WIDE] {
        let mut b = CudaBackend::new().expect("backend");
        let (flat, _) = one_slot(&mut b, g, Layout::Flat);
        let (n, rows) = (prefill_end(&g), one_slot_rows(&g));
        // The script is one that tells: rows below the top-k see everything, rows above it select and leave
        // positions out, and the window crosses a page boundary.
        for layer in 0..LAYERS {
            let r = (PAGE + 1).min(g.topk as usize - 2);
            let below = flat.sel(&g, rows, layer, r);
            assert!(below[..r + 1].iter().enumerate().all(|(i, &s)| s == i as i32) && below[r + 1] == -1, "{}", g.name);
            let above = flat.sel(&g, rows, layer, n + WINDOW + 3);
            assert!(above.iter().all(|&s| s >= 0) && above.windows(2).all(|w| w[0] < w[1]), "{}", g.name);
            assert!(above.iter().zip(0..).any(|(&s, i)| s != i), "{}: the top-k leaves no position out", g.name);
            assert!(above[0] as usize / PAGE != above[above.len() - 1] as usize / PAGE, "{}: the selection lies in one page", g.name);
            assert!(flat.attn(&g, rows, layer, n + 1).iter().any(|&v| v != 0), "{}", g.name);
        }
        assert!(n % PAGE == PAGE - 2 && n > g.topk as usize && n + 2 * WINDOW < g.capacity());
        assert!(flat.kv_rows[0][(n + WINDOW) * g.kvb()..(n + WINDOW + 1) * g.kvb()].iter().any(|&v| v != FILL), "{}: the window stored no row", g.name);
        assert!(flat.kv_rows[0][(n + WINDOW + 1) * g.kvb()..].iter().all(|&v| v == FILL), "{}: a row behind the window", g.name);
        for layout in [Layout::InOrder, Layout::Shuffled] {
            let mut b = CudaBackend::new().expect("backend");
            let (got, clean) = one_slot(&mut b, g, layout);
            let what = differing(&got, &flat);
            assert!(what.is_empty(), "{} {layout:?} against a slot without a table: {what:?}", g.name);
            assert!(clean, "{} {layout:?}: a page that no table names was written", g.name);
        }
        eprintln!(
            "{}: {} positions, top-k {}, {} rows a layer through K12: stored rows, keys, sel and K12's output equal without a table, with one in order and with a shuffled one",
            g.name,
            n + WINDOW + 1,
            g.topk,
            attended(&g).len() + 2 * WINDOW
        );
    }
}

/// Three slots in one step program, at lengths below the top-k, two positions before a page boundary above it,
/// and on a page boundary: with tables each slot's pages are scattered over one pool that all three share.
const SLOTS: usize = 3;
fn batch_lengths(g: &Geo) -> [usize; SLOTS] {
    let below = if g.topk as usize > PAGE + 8 { PAGE - 1 } else { g.topk as usize / 2 };
    [below, prefill_end(g), (g.topk as usize).next_multiple_of(PAGE) + PAGE]
}
fn batch_rows(g: &Geo, window: usize) -> usize {
    batch_lengths(g).iter().sum::<usize>() + 2 * SLOTS * window
}

fn batch<B: Backend>(b: &mut B, g: Geo, layout: Layout, window: usize) -> (Outcome, bool) {
    let lengths = batch_lengths(&g);
    let mut rig = Rig::new(b, g, layout, SLOTS, batch_rows(&g, window), 23);
    let mut first = 0;
    for (s, &n) in lengths.iter().enumerate() {
        rig.fill(s, first, n, 0, &[first + n - 1]);
        first += n;
    }
    // Two programs, the entries in two orders: a slot's rows do not depend on its place in the batch.
    let entries: Vec<(usize, u64)> = (0..SLOTS).map(|s| (s, lengths[s] as u64)).collect();
    rig.step(&entries, first, window);
    let entries: Vec<(usize, u64)> = [2, 0, 1].iter().map(|&s| (s, (lengths[s] + window) as u64)).collect();
    rig.step(&entries, first + SLOTS * window, window);
    let clean = rig.spare_pages_untouched();
    (rig.outcome(), clean)
}

#[test]
fn a_batch_of_slots_through_tables_equals_the_batch_without() {
    // Windows of 2 and 3 rows are two of the scan's instances; a slot on its own has the other two.
    for (g, window) in [(NANO, 2), (SHORT, 3), (WIDE, 2), (WIDE, 3)] {
        let mut b = CudaBackend::new().expect("backend");
        let (flat, _) = batch(&mut b, g, Layout::Flat, window);
        for layout in [Layout::InOrder, Layout::Shuffled] {
            let mut b = CudaBackend::new().expect("backend");
            let (got, clean) = batch(&mut b, g, layout, window);
            let what = differing(&got, &flat);
            assert!(what.is_empty(), "{} {layout:?}, windows of {window}: {what:?}", g.name);
            assert!(clean, "{} {layout:?}: a page that no table names was written", g.name);
        }
        // Each slot has its own rows: no two slots of the flat run hold the same.
        assert!(flat.kv_rows[0][..PAGE * g.kvb()] != flat.kv_rows[LAYERS][..PAGE * g.kvb()], "{}", g.name);
    }
}

fn rel(got: &[u8], want: &[u8]) -> f64 {
    let (g, w) = (bf16_slice_to_f32(got), bf16_slice_to_f32(want));
    let (mut d2, mut w2) = (0f64, 0f64);
    for (&g, &w) in g.iter().zip(&w) {
        assert!(g.is_finite() && w.is_finite());
        d2 += (g as f64 - w as f64).powi(2);
        w2 += (w as f64).powi(2);
    }
    assert!(w2 > 0.0);
    (d2 / w2).sqrt()
}

/// The reference backend reads the table of a slot record too, and gives bit for bit what it gives without one.
/// Against it the device is through a table what it is without: rows, keys, head weights and the selection
/// exact, and K12 at the same distance, which the table does not move by a bit.
#[test]
fn the_device_and_the_reference_agree_through_a_shuffled_table() {
    for g in [SHORT, WIDE] {
        let (want_flat, _) = one_slot(&mut ReferenceBackend::new(), g, Layout::Flat);
        let (want, clean) = one_slot(&mut ReferenceBackend::new(), g, Layout::Shuffled);
        let what = differing(&want, &want_flat);
        assert!(what.is_empty(), "{}: the reference through a shuffled table against the reference without: {what:?}", g.name);
        assert!(clean, "{}: the reference wrote a page that no table names", g.name);
        let (n, rows) = (prefill_end(&g), one_slot_rows(&g));
        let distance = |got: &Outcome| -> (f64, f64) {
            assert!(got.kv_rows == want.kv_rows, "{}: KV rows differ", g.name);
            assert!(got.index_keys == want.index_keys, "{}: indexer keys differ", g.name);
            assert!(got.head_w == want.head_w, "{}: head weights differ", g.name);
            assert!(got.sel == want.sel, "{}: the selection differs", g.name);
            let (mut all, mut all_want, mut worst) = (Vec::new(), Vec::new(), 0f64);
            for layer in 0..LAYERS {
                for r in attended(&g).into_iter().chain(n..n + 2 * WINDOW) {
                    let want = want.attn(&g, rows, layer, r);
                    worst = worst.max(rel(got.attn(&g, rows, layer, r), want)).max(rel(got.attn_split(&g, rows, layer, r), want));
                    all.extend_from_slice(got.attn(&g, rows, layer, r));
                    all_want.extend_from_slice(want);
                }
            }
            (rel(&all, &all_want), worst)
        };
        let (flat, _) = one_slot(&mut CudaBackend::new().expect("backend"), g, Layout::Flat);
        let (got, _) = one_slot(&mut CudaBackend::new().expect("backend"), g, Layout::Shuffled);
        let (without, with) = (distance(&flat), distance(&got));
        eprintln!(
            "{}: through a shuffled table the device has the reference's rows, keys and selection; K12 rel {:.3e} over all rows, {:.3e} at the worst row; without a table {:.3e} and {:.3e}",
            g.name, with.0, with.1, without.0, without.1
        );
        assert!(with == without, "{}: a table moved the device's distance from the reference", g.name);
        assert!(with.0 <= 1e-4, "{}: K12 is {:.3e} from the reference", g.name, with.0);
    }
}

/// Sample a prefill across the old limit and a step at the native window's last position. Earlier
/// keys all tie except for the rows appended here. Read back only those rows, in logical order.
#[test]
fn the_native_window_reaches_the_last_row_through_a_shuffled_table() {
    fn sample(b: &mut impl Backend, layout: Layout, rows: u32) -> Outcome {
        let g = Geo { pages: 4096, score_rows: rows, ..NANO };
        let mut r = Rig::with_layers(b, g, layout, 1, rows as usize + 1, 73, 1);
        let last = g.capacity() - 1;
        // Step first so it sees identical history. The device takes a full tile through k_dsa_scan_rows.
        // Its first two queries cannot see the rest, so only those need a reference scan.
        r.step(&[(0, last as u64)], 0, 1);
        r.fill(0, 1, rows as usize, 524_287, &[1, 2]);
        let mut out = Outcome {
            head_w: read(r.b, r.head_w, 3 * g.ih as usize * 4),
            sel: read(r.b, r.sel, 3 * g.topk as usize * 4),
            attn: read(r.b, r.attn, 3 * g.attn_row()),
            attn_split: read(r.b, r.attn_split, 3 * g.attn_row()),
            ..Default::default()
        };
        for (i, pos) in [last, 524_287, 524_288].into_iter().enumerate() {
            let at = r.tables[0].as_ref().map_or(pos, |t| t[pos / PAGE] as usize * PAGE + pos % PAGE);
            out.kv_rows.push(read(r.b, r.kv[0][0] + (at * g.kvb()) as u64, g.kvb()));
            out.index_keys.push(read(r.b, r.keys[0][0] + (at * g.ikb()) as u64, g.ikb()));
            let selected = out.sel(&g, 3, 0, i);
            assert!(selected.windows(2).all(|s| s[0] < s[1]));
            assert!(selected[0] >= 0 && (pos - 2..=pos).contains(&(*selected.last().unwrap() as usize)));
        }
        out
    }
    let want = sample(&mut ReferenceBackend::new(), Layout::Flat, 2);
    let flat = sample(&mut CudaBackend::new().expect("backend"), Layout::Flat, 32);
    let got = sample(&mut CudaBackend::new().expect("backend"), Layout::Shuffled, 32);
    let differences = differing(&flat, &got);
    assert!(differences.is_empty(), "{differences:?}");
    assert!(got.kv_rows == want.kv_rows, "KV rows differ");
    assert!(got.index_keys == want.index_keys, "indexer keys differ");
    assert!(got.head_w == want.head_w, "head weights differ");
    assert!(got.sel == want.sel, "selections differ");
    let (one, split) = (rel(&got.attn, &want.attn), rel(&got.attn_split, &want.attn));
    assert!(one <= 1e-4 && split <= 1e-4, "K12 relative error {one:e}, split {split:e}");
}

/// A float as the key K11's selection orders by (k11_dsa.cu, `okey`).
fn okey(v: f32) -> u32 {
    let b = v.to_bits();
    if b & 0x7FFF_FFFF == 0 {
        0x8000_0000
    } else if b & 0x7FFF_FFFF > 0x7F80_0000 {
        0
    } else if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// A page that is not mapped. The slot is filled past the top-k through a full table; then one page in the
/// middle is taken out of the table and a step runs at the end.
#[test]
fn a_page_that_is_not_mapped_is_neither_written_nor_read() {
    for g in [NANO, SHORT, WIDE] {
        let n = prefill_end(&g) + PAGE + 2; // the end of a page
        let rows = n + 8;
        let gone = 1usize; // positions [256, 512)
        let in_gone = |s: i32| s >= 0 && (s as usize) / PAGE == gone;
        let topk = g.topk as usize;
        assert!(n % PAGE == 0 && n - PAGE > topk && n + 1 < g.capacity());

        // Without a table: the scores of the step's row, and K12 for a selection that names nothing of the page.
        let mut b = CudaBackend::new().expect("backend");
        let mut flat = Rig::new(&mut b, g, Layout::Flat, 1, rows, 31);
        flat.fill(0, 0, n, 0, &[n - 1]);
        flat.step(&[(0, n as u64)], n, 1);
        let scores: Vec<Vec<f32>> = (0..LAYERS)
            .map(|layer| {
                // The scratch holds the scores of the last launch: select again in this layer.
                let idx = SpkDsaIndexArgs { ctl: flat.ctls, slot: flat.work_records, from_ctl: 1, ops: SPK_DSA_TOPK, ..flat.index(layer, n, 1) };
                flat.b.launch(&KernelCall::DsaIndex(&idx)).unwrap();
                read(flat.b, flat.scores, (n + 1) * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
            })
            .collect();
        let full = flat.outcome();
        // Row n + 1: the prefill's last row again, its selection without the positions of the page.
        // Row n + 2: the step's row, with the selection that the scores give once the page's count for nothing.
        let mut masked = vec![];
        for (layer, scores) in scores.iter().enumerate() {
            let last: Vec<i32> = full.sel(&g, rows, layer, n - 1).into_iter().map(|s| if in_gone(s) { -1 } else { s }).collect();
            assert!(last.contains(&-1), "{}: the last row of the prefill selected nothing of page {gone}", g.name);
            let mut order: Vec<usize> = (0..=n).filter(|p| p / PAGE != gone).collect();
            order.sort_by_key(|&p| std::cmp::Reverse((okey(scores[p]), p)));
            let mut step: Vec<i32> = order[..topk].iter().map(|&p| p as i32).collect();
            step.sort_unstable();
            assert!(step != full.sel(&g, rows, layer, n), "{}: the step selected nothing of page {gone}", g.name);
            for (r, sel) in [(n + 1, &last), (n + 2, &step)] {
                let at = (layer * rows + r) as u64;
                let bytes: Vec<u8> = sel.iter().flat_map(|s| s.to_le_bytes()).collect();
                flat.b.write(flat.sel + at * topk as u64 * 4, &bytes).unwrap();
            }
            // K12 reads a row's queries beside its selection: those of the rows the selections stand for.
            let qkv_bytes = g.qkv_w() * 2;
            for (r, from) in [(n + 1, n - 1), (n + 2, n)] {
                let q = read(flat.b, flat.qkv + ((layer * rows + from) * qkv_bytes) as u64, qkv_bytes);
                flat.b.write(flat.qkv + ((layer * rows + r) * qkv_bytes) as u64, &q).unwrap();
            }
            let record = flat.records;
            flat.attend(layer, n + 1, 1, record, 0, 0);
            flat.attend(layer, n + 2, 1, record, 0, 0);
            masked.push((last, step));
        }
        let want = flat.outcome();

        for layout in [Layout::InOrder, Layout::Shuffled] {
            let mut b = CudaBackend::new().expect("backend");
            let mut rig = Rig::new(&mut b, g, layout, 1, rows, 31);
            rig.fill(0, 0, n, 0, &[n - 1]);
            let before = rig.outcome();
            for layer in 0..LAYERS {
                assert!(before.kv_rows[layer][..n * g.kvb()] == full.kv_rows[layer][..n * g.kvb()], "{} {layout:?}: KV rows of the prefill", g.name);
                assert!(before.index_keys[layer][..n * g.ikb()] == full.index_keys[layer][..n * g.ikb()], "{} {layout:?}: keys of the prefill", g.name);
            }
            let arrays: Vec<(Dev, usize)> = (0..LAYERS).flat_map(|l| [(rig.kv[0][l], g.kvb()), (rig.keys[0][l], g.ikb())]).collect();
            let pages = rig.array_pages;
            let snapshot =
                |rig: &mut Rig<'_, CudaBackend>| -> Vec<Vec<u8>> { arrays.iter().map(|&(at, width)| read(rig.b, at, pages * PAGE * width)).collect() };

            rig.unmap(0, gone);
            // K12 for the prefill's last row: what it selected in the page counts for nothing.
            for layer in 0..LAYERS {
                let record = rig.records;
                rig.attend(layer, n - 1, 1, record, 0, 0);
            }
            // A step at the end: its row is stored, its scan passes the page by, and K12 does too.
            rig.step(&[(0, n as u64)], n, 1);
            let got = rig.outcome();
            for (layer, (_, step)) in masked.iter().enumerate() {
                assert!(got.sel(&g, rows, layer, n) == *step, "{} {layout:?} layer {layer}: the selection of a step past a page that is not mapped", g.name);
                for (what, r, as_flat) in [("the prefill's last row", n - 1, n + 1), ("the step's row", n, n + 2)] {
                    assert!(got.attn(&g, rows, layer, r) == want.attn(&g, rows, layer, as_flat), "{} {layout:?} layer {layer}: K12 of {what}", g.name);
                    assert!(
                        got.attn_split(&g, rows, layer, r) == want.attn_split(&g, rows, layer, as_flat),
                        "{} {layout:?} layer {layer}: K12 of {what}, split",
                        g.name
                    );
                    assert!(
                        got.attn(&g, rows, layer, r) != full.attn(&g, rows, layer, r),
                        "{} {layout:?} layer {layer}: the page made no difference to {what}",
                        g.name
                    );
                }
                // The step's own row was stored: it lies in a page that is mapped.
                let (kv, flat_kv) = (&got.kv_rows[layer], &full.kv_rows[layer]);
                assert!(kv[n * g.kvb()..(n + 1) * g.kvb()] == flat_kv[n * g.kvb()..(n + 1) * g.kvb()], "{} {layout:?}: the step's KV row", g.name);
            }

            // A window that begins in the page: nothing is stored anywhere, and what does not go into state
            // is what it is without a table.
            let stored = snapshot(&mut rig);
            rig.step(&[(0, (gone * PAGE + 5) as u64)], n + 3, 2);
            assert!(snapshot(&mut rig) == stored, "{} {layout:?}: a row was stored at a position whose page is not mapped", g.name);
            flat.step(&[(0, (gone * PAGE + 5) as u64)], n + 3, 2);
            let (got, want) = (rig.outcome(), flat.outcome());
            assert!(got.head_w == want.head_w, "{} {layout:?}: head weights of a window that is not stored", g.name);
            // And a window past the capacity, which a slot without a table does not store either.
            rig.step(&[(0, g.capacity() as u64)], n + 5, 2);
            assert!(snapshot(&mut rig) == stored, "{} {layout:?}: a row was stored past the capacity", g.name);
        }
    }
}

/// The tiny model end to end: an engine whose slot records name a table, in order and shuffled, emits the
/// tokens of one whose records name none. Four requests side by side, prompts over a page boundary and far over
/// the model's top-k of 16, with and without drafts. Nothing is shared between the requests: these slots have an
/// arena each, and rows are copied between those by position.
#[test]
fn an_engine_over_tabled_slots_emits_the_tokens_of_one_without() {
    const CAPACITY: u64 = 1024;
    let open = |order: Option<PageOrder>, recipe: RecipeId| -> (Engine, Tekken) {
        let mut backend: Box<dyn Backend> = Box::new(CudaBackend::new().expect("backend"));
        let store = Arc::new(MemStore::from_bytes(common::artifact(recipe)).unwrap());
        let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
        let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::V1).unwrap();
        let pool_cfg = PoolConfig { slots: 4, capacity_tokens: CAPACITY, checkpoint_budget: 64 << 20, turn_keep: 8 };
        let slots: Box<dyn StatePool> = Box::new(HostStatePool::new(arch.state_geometry(), pool_cfg, backend.as_mut()).unwrap());
        let pool: Box<dyn StatePool> = match order {
            None => slots,
            Some(order) => Box::new(PageTabledPool::new(slots, CAPACITY, order, backend.as_mut()).unwrap()),
        };
        let cfg = EngineConfig { max_context: CAPACITY as _, queue_capacity: 8, ..Default::default() };
        (Engine::open(cfg, EngineParts { arch, weights: store, backend, pool }).unwrap(), tokenizer)
    };
    let run = |engine: &Engine, tokenizer: &Tekken, k: Option<u8>| -> Vec<Vec<TokenId>> {
        let texts = [
            "The quick brown fox jumps over the lazy dog. ",
            "A tiny model reads the text and writes it back. ",
            "Pages of two hundred and fifty-six positions. ",
            "One pool for all slots, and a table for each. ",
        ];
        let lengths = [230usize, 300, 517, 40];
        let streams: Vec<_> = texts
            .iter()
            .zip(lengths)
            .map(|(text, n)| {
                let mut prompt = vec![1];
                tokenizer.encode(&text.repeat(80), &mut prompt);
                assert!(prompt.len() >= n);
                prompt.truncate(n);
                engine.submit(GenerateRequest { k, cache: CachePolicy::Bypass, ignore_eos: true, ..GenerateRequest::greedy(prompt, 60) }).unwrap()
            })
            .collect();
        streams
            .into_iter()
            .map(|s| {
                let events: Vec<Event> = s.collect_blocking();
                assert!(matches!(finish_reason(&events), Some(FinishReason::Length)), "{events:?}");
                emitted_tokens(&events)
            })
            .collect()
    };
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        for k in [Some(0), None] {
            let (flat, tokenizer) = open(None, recipe);
            let want = run(&flat, &tokenizer, k);
            assert!(want.iter().all(|t| t.len() == 60));
            drop(flat);
            for order in [PageOrder::InOrder, PageOrder::Shuffled(5)] {
                assert!(order == PageOrder::InOrder || order.table(4) != [0, 1, 2, 3], "the seed shuffles nothing");
                let (engine, tokenizer) = open(Some(order), recipe);
                let got = run(&engine, &tokenizer, k);
                assert_eq!(got, want, "{} with K {k:?}, tables {order:?}", recipe.name());
            }
        }
    }
}

/// The same model over one pool of pages that the slots share (`--kv-pool`): conversations that go on, requests
/// that have a text in common and part in the middle of a page, and prompts that come again, all of it four at
/// a time and with the prefix cache on. The tokens are those of slots with an arena each, in a pool that keeps every
/// conversation and in one with room for two, where requests wait and the conversations of others go.
#[test]
fn an_engine_over_one_pool_emits_the_tokens_of_one_with_arenas() {
    const CAPACITY: u64 = 1024;
    let open = |pages: Option<u64>, recipe: RecipeId| -> (Engine, Tekken) {
        let mut backend: Box<dyn Backend> = Box::new(CudaBackend::new().expect("backend"));
        let store = Arc::new(MemStore::from_bytes(common::artifact(recipe)).unwrap());
        let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
        let arch = arch_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::V1).unwrap();
        let (geom, cfg) = (arch.state_geometry(), PoolConfig { slots: 4, capacity_tokens: CAPACITY, checkpoint_budget: 64 << 20, turn_keep: 8 });
        let pool = match pages {
            None => HostStatePool::new(geom, cfg, backend.as_mut()),
            Some(pages) => HostStatePool::shared(geom, cfg, KvPoolConfig::of(pages * KvPoolConfig::PAGE), backend.as_mut()),
        };
        let cfg = EngineConfig { max_context: CAPACITY as _, queue_capacity: 8, ..Default::default() };
        (Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool.unwrap()) }).unwrap(), tokenizer)
    };
    let run = |engine: &Engine, tokenizer: &Tekken, k: Option<u8>| -> Vec<Vec<TokenId>> {
        let text = |text: &str, n: usize| {
            let mut prompt = vec![1];
            tokenizer.encode(&text.repeat(80), &mut prompt);
            prompt.truncate(n);
            assert_eq!(prompt.len(), n);
            prompt
        };
        let at_once = |prompts: &[Vec<TokenId>]| -> Vec<Vec<TokenId>> {
            let ask = |p: &Vec<TokenId>| engine.submit(GenerateRequest { k, ignore_eos: true, ..GenerateRequest::greedy(p.clone(), 60) }).unwrap();
            let streams: Vec<_> = prompts.iter().map(ask).collect();
            let answer = |events: Vec<Event>| {
                assert!(matches!(finish_reason(&events), Some(FinishReason::Length)), "{events:?}");
                emitted_tokens(&events)
            };
            streams.into_iter().map(|s| answer(s.collect_blocking())).collect()
        };
        let first = [
            text("The quick brown fox jumps over the lazy dog. ", 230),
            text("A tiny model reads the text and writes it back. ", 300),
            text("Pages of two hundred and fifty-six positions. ", 517),
            text("One pool for all slots, and a table for each. ", 40),
        ];
        let said = at_once(&first);
        // One goes on where it was; three have the longest text in common and part from it in the middle of its
        // third page.
        let next = |of: usize, more: &str| [&first[of][..], &said[of][..], &text(more, 30)[1..]].concat();
        let about = |more: &str| [&first[2][..], &text(more, 20)[1..]].concat();
        let second = [next(1, "And then? "), about("Who wrote it? "), about("What is it for? "), about("Why so many? ")];
        let then = at_once(&second);
        [said, then, at_once(&first), at_once(&second)].concat()
    };
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        for k in [Some(0), None] {
            let (flat, tokenizer) = open(None, recipe);
            let want = run(&flat, &tokenizer, k);
            assert!(want.iter().all(|t| t.len() == 60));
            drop(flat);
            for pages in [64, 9] {
                let (engine, tokenizer) = open(Some(pages), recipe);
                let got = run(&engine, &tokenizer, k);
                let (st, what) = (engine.stats(), format!("{} with K {k:?}, a pool of {pages} pages", recipe.name()));
                assert_eq!(got, want, "{what}");
                assert!(st.kv_pages.copies > 0, "{what}: nobody parted in the middle of a page: {st:?}");
                let tight = pages == 9;
                assert_eq!((st.waited_for_pages > 0, st.kv_pages.evicted > 0, st.ended_for_pages), (tight, tight, 0), "{what}: {st:?}");
            }
        }
    }
}

/// Timing aid, not a check: what a page table costs K11 and K12 by themselves, at the served model's geometry.
/// A step of K = 2 for one slot and for eight, at context lengths up to 262,144: the append (with the indexer
/// projection in front of it, which no table touches), the scan with its selection, and K12. The state is
/// synthetic, the same for every slot. The three layouts take turns, a call each first and then `CALLS` back to
/// back, and a line gives the median over the turns of a layout's time against the slot without a table in
/// the same turn, with the lowest and the highest; the selections and K12's output are compared on the way.
///
/// `flock /tmp/sp-gpu.lock cargo test --release -p sparkplug-cuda --features cuda --test paged time_ -- --ignored --nocapture --test-threads 1`;
/// `SPARKPLUG_PAGED_LENGTHS=4096,65536` for other lengths, `SPARKPLUG_PAGED_TURNS` for more turns than 9.
#[test]
#[ignore = "timing aid"]
fn time_k11_and_k12_through_a_table() {
    const WINDOW: usize = 3;
    const CALLS: usize = 16;
    let env = |name: &str| std::env::var(name).ok();
    let lengths: Vec<usize> =
        env("SPARKPLUG_PAGED_LENGTHS").map_or(vec![4096, 16384, 65536, 262_144], |v| v.split(',').map(|n| n.parse().expect("a length")).collect());
    let turns: usize = env("SPARKPLUG_PAGED_TURNS").map_or(9, |v| v.parse().expect("a number of turns"));
    let layouts = [Layout::Flat, Layout::InOrder, Layout::Shuffled];
    let median = |v: &mut Vec<f64>| -> (f64, f64, f64) {
        v.sort_by(|a, b| a.total_cmp(b));
        (v[v.len() / 2], v[0], v[v.len() - 1])
    };
    for len in lengths {
        assert!(len % PAGE == 0 && len > NANO.topk as usize, "a length is whole pages over the top-k");
        let g = Geo { pages: len / PAGE + 1, ..NANO };
        // The records of one slot: codes that are numbers, scales that are powers of two.
        let code = |i: usize| {
            let c = mix(i as u64) as u8;
            if c & 0x7F == 0x7F {
                c ^ 1
            } else {
                c
            }
        };
        let scale = |i: usize| (2.0f32).powi(-((mix(i as u64 ^ 0x5CA1E) % 4) as i32) - 2).to_le_bytes();
        let (hd, idim) = (g.hd as usize, g.idim as usize);
        let mut kv = vec![0u8; len * g.kvb()];
        for (p, row) in kv.chunks_exact_mut(g.kvb()).enumerate() {
            row[..2 * hd].iter_mut().enumerate().for_each(|(i, c)| *c = code(p * 2 * hd + i));
            row[2 * hd..].chunks_exact_mut(4).enumerate().for_each(|(i, sc)| sc.copy_from_slice(&scale(p * 8 + i)));
        }
        let mut keys = vec![0u8; len * g.ikb()];
        for (p, rec) in keys.chunks_exact_mut(g.ikb()).enumerate() {
            rec[..idim].iter_mut().enumerate().for_each(|(i, c)| *c = code((len + p) * 2 * hd + i));
            rec[idim..].copy_from_slice(&scale(len * 8 + p));
        }
        for slots in [1usize, 8] {
            let rows = slots * WINDOW;
            let mut backends: Vec<CudaBackend> = layouts.iter().map(|_| CudaBackend::new().expect("backend")).collect();
            let mut rigs: Vec<Rig<'_, CudaBackend>> =
                backends.iter_mut().zip(layouts).map(|(b, layout)| Rig::with_layers(b, g, layout, slots, rows, 47, 1)).collect();
            let entries: Vec<(usize, u64)> = (0..slots).map(|s| (s, len as u64)).collect();
            let mut calls = vec![];
            for rig in &mut rigs {
                (0..slots).for_each(|s| rig.store(s, &kv, &keys));
                let (rows, entry_rows) = rig.stage(&entries, WINDOW);
                let idx = SpkDsaIndexArgs { ctl: rig.ctls, slot: rig.work_records, from_ctl: 1, ops: SPK_DSA_APPEND, entry_rows, ..rig.index(0, 0, rows) };
                let att = SpkSmqaArgs {
                    qkv: rig.qkv,
                    sel: rig.sel,
                    out: rig.attn_split,
                    ctl: rig.ctls,
                    slot: rig.work_records,
                    rows: rows as u32,
                    kv_layer: 0,
                    heads: g.qh,
                    head_dim: g.hd,
                    topk: g.topk,
                    row_sel: SPK_ROWS_ALL,
                    entry_rows,
                    parts: rig.parts,
                    parts_floats: rig.parts_floats,
                };
                calls.push((idx, SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..idx }, att));
            }
            // Once before any time is taken, and the three computed the same.
            let mut first: Option<(Vec<u8>, Vec<u8>)> = None;
            for (rig, (append, topk, attend)) in rigs.iter_mut().zip(&calls) {
                for call in [KernelCall::DsaIndex(append), KernelCall::DsaIndex(topk), KernelCall::SmqaAttend(attend)] {
                    rig.b.launch(&call).unwrap();
                }
                let got = (read(rig.b, rig.sel, rows * g.topk as usize * 4), read(rig.b, rig.attn_split, rows * g.attn_row()));
                assert!(got.1.iter().any(|&v| v != 0));
                assert!(first.get_or_insert_with(|| got.clone()) == &got, "{len} positions, {slots} slots: a layout selects or attends differently");
            }
            // [kernel][layout][first call or back to back] → a time a turn, in µs a call.
            let mut times = vec![vec![[vec![], vec![]]; layouts.len()]; 3];
            for turn in 0..turns {
                for i in 0..layouts.len() {
                    let l = (i + turn) % layouts.len();
                    let (rig, (append, topk, attend)) = (&mut rigs[l], &calls[l]);
                    for (k, call) in [KernelCall::DsaIndex(append), KernelCall::DsaIndex(topk), KernelCall::SmqaAttend(attend)].iter().enumerate() {
                        rig.b.sync().unwrap();
                        let t = std::time::Instant::now();
                        rig.b.launch(call).unwrap();
                        rig.b.sync().unwrap();
                        times[k][l][0].push(t.elapsed().as_secs_f64() * 1e6);
                        let t = std::time::Instant::now();
                        for _ in 0..CALLS {
                            rig.b.launch(call).unwrap();
                        }
                        rig.b.sync().unwrap();
                        times[k][l][1].push(t.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
                    }
                }
            }
            for (k, kernel) in ["K11 append", "K11 scan and select", "K12"].iter().enumerate() {
                for (m, mode) in ["first call", "back to back"].iter().enumerate() {
                    let (flat_us, flat_min, _) = median(&mut times[k][0][m].clone());
                    let mut line = format!("{len:>7} positions, {slots} slot(s), {kernel}, {mode}: without a table {flat_us:.1} µs (fastest {flat_min:.1})");
                    for (l, layout) in layouts.iter().enumerate().skip(1) {
                        let mut ratios: Vec<f64> = times[k][l][m].iter().zip(&times[k][0][m]).map(|(t, flat)| t / flat).collect();
                        let (mid, low, high) = median(&mut ratios);
                        let (us, fastest, _) = median(&mut times[k][l][m].clone());
                        line += &format!("; {layout:?} {us:.1} µs (fastest {fastest:.1}), ×{mid:.4} [{low:.4}, {high:.4}]");
                    }
                    eprintln!("{line}");
                }
            }
        }
    }
}

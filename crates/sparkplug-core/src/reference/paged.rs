//! K11 `dsa_index` and K12 `smqa_attend` over a paged KV pool (ADR-017): what [`super::k11`] and
//! [`super::k12`] compute, with one more step from a position to its row.
//!
//! In a contiguous arena position `p` of KV layer `l` is row `p` of `kv_rows[l]` and of
//! `index_keys[l]`. In a pool a slot has a page table, and `p` is row
//! `table[p >> shift] << shift | p & mask` of the layer's part of the pool
//! ([`crate::state::paged`]). The slot record of a call names those parts in `kv_rows` and
//! `index_keys`, one for each layer and the same for every slot; `capacity_tokens` stays the most
//! positions a slot may have. Nothing else differs: the same values go through the same operations in
//! the same order, so every output and every stored byte is the contiguous kernel's, bit for bit,
//! whichever physical pages the table names. The tests hold both to that.
//!
//! The selection K11 writes is in positions, as before; K12 finds their rows itself. A run of
//! positions inside one page is contiguous, which is what lets K11's scan read a page of keys at once.
//!
//! The reference backend comes here for a call whose slot record has a page table ([`dsa_index_tabled`],
//! [`smqa_attend_tabled`]).
use super::common::{fp8_dequant, fp8_quant, invalid, larger_first, layer_norm, read_ctl, selected_rows, slot, Matrix};
use super::k11::{decode_kv_row, encode_kv_row};
use super::Mem;
use crate::backend::{Dev, SpkDsaIndexArgs, SpkSlotView, SpkSmqaArgs, SPK_DSA_APPEND, SPK_DSA_PACKED_NORMS, SPK_DSA_TOPK, SPK_KV_PAGE_SHIFT};
use crate::error::BackendError;
use crate::geometry::{index_key_bytes, kv_row_bytes};
use crate::ids::SlotId;
use crate::state::paged::{PagedPool, PagedPoolError, UNMAPPED};

/// A slot's page table, as a kernel has it.
#[derive(Debug, Clone, Copy)]
pub struct PageMap<'a> {
    /// Entry `i`: the physical page of positions `[i << page_shift, (i + 1) << page_shift)`.
    pub table: &'a [u32],
    pub page_shift: u32,
}

impl<'a> PageMap<'a> {
    /// The page table of a slot of `pool`.
    pub fn of(pool: &'a PagedPool, slot: SlotId) -> Result<PageMap<'a>, PagedPoolError> {
        Ok(PageMap { table: pool.page_table_slice(slot)?, page_shift: pool.page_shift() })
    }

    /// The row, in every layer's part of the pool, of position `pos`.
    pub fn row(&self, pos: u64) -> Result<u64, BackendError> {
        if self.page_shift > 31 {
            return invalid("a page of more than 2^31 positions");
        }
        let entry = usize::try_from(pos >> self.page_shift).ok().and_then(|page| self.table.get(page));
        match entry {
            None => invalid(format!("position {pos} lies behind the slot's page table")),
            Some(&UNMAPPED) => invalid(format!("position {pos} lies in a page that is not mapped")),
            Some(&page) => Ok(((page as u64) << self.page_shift) | (pos & ((1u64 << self.page_shift) - 1))),
        }
    }

    /// The records of positions `[0, end)` of the array at `plane`, `width` bytes each, in the order of
    /// the positions: page by page, a read for each.
    fn records(&self, m: &Mem, plane: Dev, end: usize, width: usize) -> Result<Vec<u8>, BackendError> {
        let per = 1usize << self.page_shift.min(31);
        let mut out = Vec::with_capacity(end * width);
        for start in (0..end).step_by(per) {
            let n = per.min(end - start);
            out.extend(m.read(plane + self.row(start as u64)? * width as u64, n * width)?);
        }
        Ok(out)
    }
}

/// The page table that a slot record names, as a kernel reads it: an entry for every page of
/// `1 << SPK_KV_PAGE_SHIFT` positions below the slot's capacity.
fn table_of(m: &Mem, sv: &SpkSlotView) -> Result<Vec<u32>, BackendError> {
    let Ok(entries) = usize::try_from(sv.capacity_tokens.div_ceil(1 << SPK_KV_PAGE_SHIFT)) else {
        return invalid("a slot of more positions than a page table holds");
    };
    Ok(m.read(sv.page_table, entries * 4)?.chunks_exact(4).map(|e| u32::from_le_bytes(e.try_into().unwrap())).collect())
}

/// The row of position `pos` in a slot whose record `sv` has a page table.
pub(super) fn record(m: &Mem, sv: &SpkSlotView, pos: u64) -> Result<u64, BackendError> {
    PageMap { table: &table_of(m, sv)?, page_shift: SPK_KV_PAGE_SHIFT }.row(pos)
}

/// K11 for a slot record `sv` that has a page table: [`dsa_index_paged`] through it.
pub(super) fn dsa_index_tabled(m: &mut Mem, a: &SpkDsaIndexArgs, sv: &SpkSlotView) -> Result<(), BackendError> {
    let table = table_of(m, sv)?;
    dsa_index_paged(m, a, &PageMap { table: &table, page_shift: SPK_KV_PAGE_SHIFT })
}

/// K12 for a slot record `sv` that has a page table: [`smqa_attend_paged`] through it.
pub(super) fn smqa_attend_tabled(m: &mut Mem, a: &SpkSmqaArgs, sv: &SpkSlotView) -> Result<(), BackendError> {
    let table = table_of(m, sv)?;
    smqa_attend_paged(m, a, &PageMap { table: &table, page_shift: SPK_KV_PAGE_SHIFT })
}

/// K11 through a page table: [`super::k11::dsa_index`] for a slot whose rows lie where `pages` says.
pub fn dsa_index_paged(m: &mut Mem, a: &SpkDsaIndexArgs, pages: &PageMap<'_>) -> Result<(), BackendError> {
    let sv = slot(m, a.slot, "DSA")?;
    let l = a.kv_layer as usize;
    if l >= sv.kv_layers as usize {
        return invalid("kv_layer out of range");
    }
    let (hd, qh, ih, idim) = (a.head_dim as usize, a.q_heads as usize, a.idx_heads as usize, a.idx_dim as usize);
    let d = a.wk_wp.k as usize;
    let kvb = kv_row_bytes(a.head_dim) as u64;
    let ikb = index_key_bytes(a.idx_dim) as u64;
    let base = if a.from_ctl != 0 { read_ctl(m, a.ctl)?.position + a.start_position } else { a.start_position };
    let rows = selected_rows(m, a.rows, a.row_sel, a.ctl)?;
    let qkv_w = qh * hd + 2 * hd;
    if a.ops & SPK_DSA_APPEND != 0 {
        let wkp = Matrix::load(m, &a.wk_wp)?;
        if wkp.n() != idim + ih {
            return invalid("wk_wp must have idx_dim + idx_heads rows");
        }
        let packed = a.ops & SPK_DSA_PACKED_NORMS != 0;
        let (qb, kb) = if packed { (d + idim, d + idim) } else { (d, idim) };
        let (qn_w, qn_b) = (m.bf16(a.q_norm, d)?, m.bf16(a.q_norm + 2 * qb as u64, d)?);
        let (kn_w, kn_b) = (m.bf16(a.k_norm, idim)?, m.bf16(a.k_norm + 2 * kb as u64, idim)?);
        for &r in &rows {
            let p = base + r as u64;
            if p >= sv.capacity_tokens {
                return invalid("position beyond the slot's capacity");
            }
            // The one step that is new: the position's row in the pool.
            let at = pages.row(p)?;
            let qkv = m.bf16(a.qkv + (r * qkv_w * 2) as u64, qkv_w)?;
            let row = encode_kv_row(&qkv[qh * hd..qh * hd + hd], &qkv[qh * hd + hd..]);
            m.write(sv.kv_rows[l] + at * kvb, &row)?;
            let x = m.bf16(a.x + (r * d * 2) as u64, d)?;
            let mut kw = vec![0.0; idim + ih];
            wkp.matvec_lanes64(&x, &mut kw);
            let key = layer_norm(&kw[..idim], &kn_w, &kn_b, 1e-6);
            let (codes, s) = fp8_quant(&key);
            let mut rec = codes;
            rec.extend(s.to_le_bytes());
            m.write(sv.index_keys[l] + at * ikb, &rec)?;
            let hs = 1.0 / ((idim as f32).sqrt() * (ih as f32).sqrt());
            let hw: Vec<f32> = kw[idim..].iter().map(|v| v * hs).collect();
            m.put_f32(a.head_w + (r * ih * 4) as u64, &hw)?;
            m.put_bf16(a.x_ln + (r * d * 2) as u64, &layer_norm(&x, &qn_w, &qn_b, 1e-6))?;
        }
    }
    if a.ops & SPK_DSA_TOPK != 0 {
        let topk = a.topk as usize;
        for &r in &rows {
            let p = base + r as u64;
            let q = m.bf16(a.q_idx + (r * ih * idim * 2) as u64, ih * idim)?;
            let hw = m.f32s(a.head_w + (r * ih * 4) as u64, ih)?;
            let end = p as usize + 1;
            let mut sel: Vec<i32> = if end <= topk {
                (0..end as i32).collect()
            } else {
                let keys = pages.records(m, sv.index_keys[l], end, ikb as usize)?;
                let mut scored: Vec<(f32, usize)> = (0..end)
                    .map(|s| {
                        let rec = &keys[s * ikb as usize..(s + 1) * ikb as usize];
                        let sc = f32::from_le_bytes(rec[idim..idim + 4].try_into().unwrap());
                        let key = fp8_dequant(&rec[..idim], sc);
                        let score = (0..ih).map(|h| hw[h] * q[h * idim..(h + 1) * idim].iter().zip(&key).map(|(x, y)| x * y).sum::<f32>().max(0.0)).sum();
                        (score, s)
                    })
                    .collect();
                // Highest scores first, NaNs last; ties go to the higher position, as in k11.
                scored.sort_by(|x, y| larger_first(x.0, y.0).then(y.1.cmp(&x.1)));
                let mut s: Vec<i32> = scored[..topk].iter().map(|v| v.1 as i32).collect();
                s.sort_unstable();
                s
            };
            sel.resize(topk, -1);
            m.put_i32(a.sel + (r * topk * 4) as u64, &sel)?;
        }
    }
    Ok(())
}

/// K12 through a page table: [`super::k12::smqa_attend`] for a slot whose rows lie where `pages` says.
pub fn smqa_attend_paged(m: &mut Mem, a: &SpkSmqaArgs, pages: &PageMap<'_>) -> Result<(), BackendError> {
    let sv = slot(m, a.slot, "SMQA")?;
    let l = a.kv_layer as usize;
    if l >= sv.kv_layers as usize {
        return invalid("kv_layer out of range");
    }
    let (h, hd, topk) = (a.heads as usize, a.head_dim as usize, a.topk as usize);
    let kvb = kv_row_bytes(a.head_dim) as u64;
    let qkv_w = h * hd + 2 * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    for r in selected_rows(m, a.rows, a.row_sel, a.ctl)? {
        let q = m.bf16(a.qkv + (r * qkv_w * 2) as u64, h * hd)?;
        let sel = m.i32s(a.sel + (r * topk * 4) as u64, topk)?;
        let mut kv = vec![];
        for &s in sel.iter().filter(|&&s| s >= 0) {
            if s as u64 >= sv.capacity_tokens {
                return invalid("selected position beyond capacity");
            }
            let row = m.read(sv.kv_rows[l] + pages.row(s as u64)? * kvb, kvb as usize)?;
            kv.push(decode_kv_row(&row, hd));
        }
        if kv.is_empty() {
            return invalid("no position selected");
        }
        let mut out = vec![0.0f32; h * hd];
        for hh in 0..h {
            let qh = &q[hh * hd..(hh + 1) * hd];
            let sc: Vec<f32> = kv.iter().map(|(k, _)| k.iter().zip(qh).map(|(x, y)| x * y).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f32 = p.iter().sum();
            for (i, (_, v)) in kv.iter().enumerate() {
                for c in 0..hd {
                    out[hh * hd + c] += p[i] / z * v[c];
                }
            }
        }
        m.put_bf16(a.out + (r * h * hd * 2) as u64, &out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{k11, k12};
    use super::*;
    use crate::backend::SpkWeight;
    use crate::numerics::f32_to_bf16_bytes;
    use crate::state::paged::{CowAction, PagedPoolConfig};
    use crate::weights::TensorFormat;

    /// Two KV layers, as a trunk mixer and the drafter's are; a head dimension of two scale groups, the
    /// second one short; and a top-k that a context of a few pages exceeds.
    const LAYERS: usize = 2;
    const QH: usize = 3;
    const HD: usize = 160;
    const IH: usize = 2;
    const IDIM: usize = 16;
    const D: usize = 64;
    const TOPK: usize = 8;
    /// The most rows of a window.
    const ROWS: usize = 8;
    const KVB: u64 = kv_row_bytes(HD as u32) as u64;
    const IKB: u64 = index_key_bytes(IDIM as u32) as u64;
    /// Bytes of one row's outputs in one layer: selection, head weights, `x_ln`, attention.
    const OUT: [usize; 4] = [TOPK * 4, IH * 4, D * 2, QH * HD * 2];

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }
        /// Values BF16 holds exactly: multiples of 1/64 in [−4, 4).
        fn values(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| (self.below(512) as f32 - 256.0) / 64.0).collect()
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.below(256) as u8).collect()
        }
    }

    /// Memory that holds what an engine would have left there.
    fn noise(m: &mut Mem, rng: &mut Rng, bytes: u64) -> Dev {
        let at = m.alloc(bytes);
        m.write(at, &rng.bytes(bytes as usize)).unwrap();
        at
    }

    fn bf16(m: &mut Mem, v: &[f32]) -> Dev {
        let at = m.alloc(v.len() as u64 * 2);
        m.write(at, &f32_to_bf16_bytes(v)).unwrap();
        at
    }

    /// The weights of the layers and the buffers of a call.
    struct Rig {
        m: Mem,
        wk_wp: [SpkWeight; LAYERS],
        q_norm: [Dev; LAYERS],
        k_norm: [Dev; LAYERS],
        qkv: Dev,
        x: Dev,
        q_idx: Dev,
        /// `sel`, `head_w`, `x_ln`, `out`.
        outputs: [Dev; 4],
    }

    impl Rig {
        fn new(seed: u64) -> Rig {
            let (mut m, mut rng) = (Mem::default(), Rng(seed));
            let mut weight = |m: &mut Mem| {
                let v = rng.values((IDIM + IH) * D);
                let dev = bf16(m, &v);
                SpkWeight {
                    dev,
                    bytes: v.len() as u64 * 2,
                    format: TensorFormat::RawBf16 as u32,
                    n: (IDIM + IH) as u32,
                    k: D as u32,
                    stride_bytes: D as u64 * 2,
                    ..Default::default()
                }
            };
            let wk_wp = [weight(&mut m), weight(&mut m)];
            let mut norm = |m: &mut Mem, n: usize| bf16(m, &rng.values(2 * n));
            let q_norm = [norm(&mut m, D), norm(&mut m, D)];
            let k_norm = [norm(&mut m, IDIM), norm(&mut m, IDIM)];
            let (qkv, x, q_idx) = (m.alloc((ROWS * (QH + 2) * HD * 2) as u64), m.alloc((ROWS * D * 2) as u64), m.alloc((ROWS * IH * IDIM * 2) as u64));
            let outputs = OUT.map(|bytes| m.alloc((ROWS * bytes) as u64));
            Rig { m, wk_wp, q_norm, k_norm, qkv, x, q_idx, outputs }
        }

        /// A contiguous slot of `capacity` positions, or the parts of a pool of as many, and its record.
        fn arena(&mut self, rng: &mut Rng, positions: u64, capacity: u64) -> (SpkSlotView, Dev) {
            let mut view = SpkSlotView { capacity_tokens: capacity, kv_layers: LAYERS as u32, ..Default::default() };
            for l in 0..LAYERS {
                view.kv_rows[l] = noise(&mut self.m, rng, positions * KVB);
                view.index_keys[l] = noise(&mut self.m, rng, positions * IKB);
            }
            let record = self.m.alloc(SpkSlotView::BYTES as u64);
            self.m.write(record, &view.to_bytes()).unwrap();
            (view, record)
        }

        /// One window: K11 appends its rows at `start` on and selects for each, K12 attends, in every
        /// layer. The inputs of a row are a function of its token, its position and the layer. Returns
        /// each row's outputs, all layers', byte for byte.
        fn window(&mut self, record: Dev, start: u64, tokens: &[u32], pages: Option<&PageMap<'_>>) -> Result<Vec<Vec<u8>>, BackendError> {
            let rows = tokens.len();
            let mut out = vec![vec![]; rows];
            for l in 0..LAYERS {
                for (r, &token) in tokens.iter().enumerate() {
                    let mut rng = Rng(((token as u64) << 32) ^ ((start + r as u64) << 8) ^ l as u64);
                    self.m.write(self.qkv + (r * (QH + 2) * HD * 2) as u64, &f32_to_bf16_bytes(&rng.values((QH + 2) * HD)))?;
                    self.m.write(self.x + (r * D * 2) as u64, &f32_to_bf16_bytes(&rng.values(D)))?;
                    self.m.write(self.q_idx + (r * IH * IDIM * 2) as u64, &f32_to_bf16_bytes(&rng.values(IH * IDIM)))?;
                }
                // Whatever a kernel leaves out is not what the other one's call left there.
                for (at, bytes) in self.outputs.into_iter().zip(OUT) {
                    self.m.fill(at, (ROWS * bytes) as u64, if pages.is_some() { 0x5A } else { 0xA5 })?;
                }
                let [sel, head_w, x_ln, attended] = self.outputs;
                let index = SpkDsaIndexArgs {
                    qkv: self.qkv,
                    x: self.x,
                    q_idx: self.q_idx,
                    wk_wp: self.wk_wp[l],
                    q_norm: self.q_norm[l],
                    k_norm: self.k_norm[l],
                    head_w,
                    x_ln,
                    sel,
                    slot: record,
                    start_position: start,
                    ops: SPK_DSA_APPEND | SPK_DSA_TOPK,
                    rows: rows as u32,
                    kv_layer: l as u32,
                    topk: TOPK as u32,
                    q_heads: QH as u32,
                    head_dim: HD as u32,
                    idx_heads: IH as u32,
                    idx_dim: IDIM as u32,
                    ..Default::default()
                };
                let attend = SpkSmqaArgs {
                    qkv: self.qkv,
                    sel,
                    out: attended,
                    slot: record,
                    rows: rows as u32,
                    kv_layer: l as u32,
                    heads: QH as u32,
                    head_dim: HD as u32,
                    topk: TOPK as u32,
                    ..Default::default()
                };
                match pages {
                    Some(pages) => {
                        dsa_index_paged(&mut self.m, &index, pages)?;
                        smqa_attend_paged(&mut self.m, &attend, pages)?;
                    }
                    None => {
                        k11::dsa_index(&mut self.m, &index)?;
                        k12::smqa_attend(&mut self.m, &attend)?;
                    }
                }
                for (at, bytes) in self.outputs.into_iter().zip(OUT) {
                    for (r, row) in out.iter_mut().enumerate() {
                        row.extend(self.m.read(at + (r * bytes) as u64, bytes)?);
                    }
                }
            }
            Ok(out)
        }

        /// The stored bytes of a position, all layers': KV row, then indexer key.
        fn stored(&self, view: &SpkSlotView, row: u64) -> Vec<u8> {
            let layer = |l: usize| {
                [self.m.read(view.kv_rows[l] + row * KVB, KVB as usize).unwrap(), self.m.read(view.index_keys[l] + row * IKB, IKB as usize).unwrap()].concat()
            };
            (0..LAYERS).flat_map(layer).collect()
        }
    }

    /// The outputs of two runs of a window, every element of every buffer: equal bytes are equal bits.
    fn same(flat: &[Vec<u8>], paged: &[Vec<u8>], what: &str) {
        assert_eq!(flat.len(), paged.len(), "{what}");
        for (r, (a, b)) in flat.iter().zip(paged).enumerate() {
            let mut at = 0;
            for l in 0..LAYERS {
                for (name, bytes) in ["sel", "head_w", "x_ln", "out"].into_iter().zip(OUT) {
                    assert!(a[at..at + bytes] == b[at..at + bytes], "{what}: row {r}, layer {l}: {name} differs");
                    at += bytes;
                }
            }
            assert_eq!((at, at), (a.len(), b.len()));
        }
    }

    /// A pool and the bytes of its pages: what an engine with a paged pool does around a window.
    struct Paged {
        pool: PagedPool,
        view: SpkSlotView,
        record: Dev,
    }

    impl Paged {
        fn new(rig: &mut Rig, rng: &mut Rng, page_tokens: u32, total_pages: u32, slots: u32, capacity: u64) -> Paged {
            let pool = PagedPool::new(PagedPoolConfig::for_context(page_tokens, (total_pages * page_tokens) as u64, slots, capacity, 4)).unwrap();
            let (view, record) = rig.arena(rng, (total_pages * page_tokens) as u64, capacity);
            Paged { pool, view, record }
        }

        /// What the pool leaves to its caller: the bytes of a page, in every layer.
        fn copy(&self, rig: &mut Rig, action: Option<CowAction>) {
            let Some(CowAction::Copy { src_phys, dst_phys }) = action else { return };
            let per = self.pool.page_tokens() as u64;
            for l in 0..LAYERS {
                for (plane, width) in [(self.view.kv_rows[l], KVB), (self.view.index_keys[l], IKB)] {
                    rig.m.copy(plane + dst_phys as u64 * per * width, plane + src_phys as u64 * per * width, per * width).unwrap();
                }
            }
        }

        /// A window at the slot's end; `kept` of its rows stay. With `eager` the slot's end takes all rows
        /// and goes back; otherwise it only ever takes those that stay.
        fn window(&mut self, rig: &mut Rig, slot: SlotId, tokens: &[u32], kept: usize, eager: bool) -> Vec<Vec<u8>> {
            let len = self.pool.slot_len(slot).unwrap();
            let prepared = self.pool.prepare_append(slot, tokens.len() as u64).unwrap();
            self.copy(rig, prepared.cow);
            let out = rig.window(self.record, len, tokens, Some(&PageMap::of(&self.pool, slot).unwrap())).unwrap();
            if eager {
                self.pool.append(slot, tokens.len() as u64).unwrap();
                self.pool.rollback_slot_to(slot, len + kept as u64).unwrap();
            } else {
                self.pool.append(slot, kept as u64).unwrap();
            }
            self.pool.check();
            out
        }

        fn stored(&self, rig: &Rig, slot: SlotId, pos: u64) -> Vec<u8> {
            rig.stored(&self.view, PageMap::of(&self.pool, slot).unwrap().row(pos).unwrap())
        }

        /// Every byte of a physical page, all layers'.
        fn page(&self, rig: &Rig, phys: u32) -> Vec<u8> {
            let per = self.pool.page_tokens() as u64;
            (0..per).flat_map(|i| rig.stored(&self.view, phys as u64 * per + i)).collect()
        }
    }

    #[test]
    fn a_position_is_the_row_its_page_table_says() {
        let map = PageMap { table: &[5, 0, UNMAPPED, 2], page_shift: 3 };
        assert_eq!([0, 7, 8, 15, 24, 31].map(|p| map.row(p).unwrap()), [40, 47, 0, 7, 16, 23]);
        for (pos, why) in [(16, "not mapped"), (23, "not mapped"), (32, "behind the slot's page table"), (u64::MAX, "behind the slot's page table")] {
            assert!(matches!(map.row(pos), Err(BackendError::Invalid(e)) if e.contains(why)), "{pos}");
        }
        assert_eq!(PageMap { table: &[9, 4], page_shift: 0 }.row(1).unwrap(), 4, "pages of one position");
        assert!(PageMap { table: &[0], page_shift: 32 }.row(0).is_err());
        // The table of a pool gives the rows the pool gives.
        let mut pool = PagedPool::new(PagedPoolConfig::for_context(4, 40, 2, 24, 0)).unwrap();
        pool.ensure_capacity_for_pos(1, 3).unwrap();
        pool.ensure_capacity_for_pos(0, 21).unwrap();
        let map = PageMap::of(&pool, 0).unwrap();
        for pos in 0..24 {
            assert_eq!(map.row(pos).unwrap(), pool.physical_location(0, pos).unwrap().row(pool.page_shift()));
        }
        assert!(map.row(24).is_err() && PageMap::of(&pool, 2).is_err());
    }

    #[test]
    fn native_positions_and_physical_rows_keep_their_high_bits() {
        use crate::backend::SpkStepCtl;

        let mut table = vec![0; 4096];
        // Last physical page K12 can name, far beyond the last logical page of a slot.
        table[4095] = (1 << 23) - 1;
        let map = PageMap { table: &table, page_shift: SPK_KV_PAGE_SHIFT };
        let ctl = SpkStepCtl { position: 1_048_575, context_len: 1_048_576, ..Default::default() };
        let decoded = SpkStepCtl::from_bytes(&ctl.to_bytes());
        assert_eq!((decoded.position, decoded.context_len), (1_048_575, 1_048_576));
        let row = map.row(decoded.position).unwrap();
        assert_eq!(i32::try_from(row), Ok(i32::MAX));
        assert_eq!((row + 1) * u64::from(kv_row_bytes(256)), 528u64 << 31);
        assert_eq!((row + 1) * u64::from(index_key_bytes(128)), 132u64 << 31);
        assert!(map.row(decoded.context_len).is_err());
    }

    /// Absolute positions are the hybrid model's causal mask. The keys before each sample are zero
    /// except at earlier samples. Ties still select logical positions, even with the pages reversed.
    #[test]
    fn native_window_samples_match_flat_append_selection_and_attention() {
        const N: u64 = 1_048_576;
        let mut rig = Rig::new(73);
        let mut arena = || {
            let mut view = SpkSlotView { capacity_tokens: N, kv_layers: LAYERS as u32, ..Default::default() };
            for layer in 0..LAYERS {
                view.kv_rows[layer] = rig.m.alloc(N * KVB);
                view.index_keys[layer] = rig.m.alloc(N * IKB);
            }
            let at = rig.m.alloc(SpkSlotView::BYTES as u64);
            rig.m.write(at, &view.to_bytes()).unwrap();
            (view, at)
        };
        let (flat, a) = arena();
        let (paged, b) = arena();
        let table: Vec<_> = (0..(N >> SPK_KV_PAGE_SHIFT) as u32).rev().collect();
        let map = PageMap { table: &table, page_shift: SPK_KV_PAGE_SHIFT };
        for start in [524_287, N - 2] {
            let want = rig.window(a, start, &[13, 61], None).unwrap();
            let got = rig.window(b, start, &[13, 61], Some(&map)).unwrap();
            same(&want, &got, &format!("window at {start}"));
            for pos in start..start + 2 {
                assert_eq!(rig.stored(&flat, pos), rig.stored(&paged, map.row(pos).unwrap()));
            }
        }
        assert!(rig.window(b, N, &[1], Some(&map)).is_err());
    }

    /// Physical pages for `need` logical ones, out of `total`.
    fn assignment(kind: usize, need: u32, total: u32, rng: &mut Rng) -> Vec<u32> {
        match kind {
            // As they come; from the top down; any of them, in any order; none next to another.
            0 => (0..need).collect(),
            1 => (0..need).map(|i| total - 1 - i).collect(),
            2 => {
                let mut all: Vec<u32> = (0..total).collect();
                for i in (1..all.len()).rev() {
                    all.swap(i, rng.below(i as u64 + 1) as usize);
                }
                all.truncate(need as usize);
                all
            }
            _ => (0..need).map(|i| 3 * (need - 1 - i) + 1).collect(),
        }
    }

    #[test]
    fn any_assignment_of_pages_gives_the_bits_of_the_contiguous_kernels() {
        let (mut dense, mut sparse, mut runs) = (0, 0, 0);
        for shift in [0u32, 2, 3, 5] {
            let per = 1u64 << shift;
            // Less than a page, whole pages, a last page that is not full; within the top-k and beyond it.
            let mut lengths = vec![1, per - 1, per, per + 1, 2 * per, 3 * per - 1, 3 * per, 4 * per + 3, 29, 40];
            lengths.retain(|&n| (1..=40).contains(&n));
            lengths.sort_unstable();
            lengths.dedup();
            for len in lengths {
                for kind in 0..4 {
                    let mut rng = Rng(len * 131 + kind as u64 * 17 + shift as u64);
                    let need = len.div_ceil(per) as u32;
                    let total = 3 * need + 2;
                    let table = assignment(kind, need, total, &mut rng);
                    let map = PageMap { table: &table, page_shift: shift };
                    let mut rig = Rig::new(len ^ 0x9E37);
                    let (flat, flat_record) = rig.arena(&mut rng, len, len);
                    let (pool, pool_record) = rig.arena(&mut rng, total as u64 * per, len);
                    let untouched: Vec<Vec<u8>> = (0..total as u64 * per).map(|row| rig.stored(&pool, row)).collect();
                    let tokens: Vec<u32> = (0..len as u32).map(|i| 1_000 + i * 7 % 97).collect();
                    let (mut p, mut turn) = (0usize, 0);
                    while p < len as usize {
                        let rows = [1, 3, 2, 4][turn % 4].min(len as usize - p);
                        let window = &tokens[p..p + rows];
                        let a = rig.window(flat_record, p as u64, window, None).unwrap();
                        let b = rig.window(pool_record, p as u64, window, Some(&map)).unwrap();
                        same(&a, &b, &format!("pages of {per}, {len} positions, assignment {kind}, window at {p}"));
                        // A row that sees more than the top-k positions selects by score.
                        let selecting = (p..p + rows).filter(|q| q + 1 > TOPK).count();
                        sparse += selecting;
                        dense += rows - selecting;
                        (p, turn) = (p + rows, turn + 1);
                    }
                    // What is stored is the same, and the pool has it where the table says and nowhere else.
                    let mut written = vec![false; (total as u64 * per) as usize];
                    for pos in 0..len {
                        let row = map.row(pos).unwrap();
                        assert!(rig.stored(&flat, pos) == rig.stored(&pool, row), "pages of {per}, {len} positions, assignment {kind}: position {pos}");
                        written[row as usize] = true;
                    }
                    for (row, before) in untouched.iter().enumerate() {
                        assert!(written[row] || rig.stored(&pool, row as u64) == *before, "row {row} of the pool was written");
                    }
                    runs += 1;
                }
            }
        }
        assert!(runs >= 100 && dense > 500 && sparse > 1_000, "{runs} runs, {dense} rows that see all, {sparse} that select");
    }

    /// The form the device's kernels have (ADR-017 §4): pages of `1 << SPK_KV_PAGE_SHIFT` positions, the table in
    /// memory and its address in the slot record. `k11::dsa_index` and `k12::smqa_attend` then read through it.
    #[test]
    fn a_record_that_names_a_table_is_read_through_it() {
        let per = 1u64 << SPK_KV_PAGE_SHIFT;
        for (kind, len) in [(0usize, per + 9), (2, 2 * per + 5), (3, per - 1)] {
            let mut rng = Rng(len + kind as u64);
            let need = len.div_ceil(per) as u32;
            let total = 3 * need + 2;
            let table = assignment(kind, need, total, &mut rng);
            let map = PageMap { table: &table, page_shift: SPK_KV_PAGE_SHIFT };
            let mut rig = Rig::new(len ^ 0x51);
            let (flat, flat_record) = rig.arena(&mut rng, len, len);
            let (mut pool, pool_record) = rig.arena(&mut rng, total as u64 * per, len);
            pool.page_table = rig.m.alloc(table.len() as u64 * 4);
            rig.m.write(pool.page_table, &table.iter().flat_map(|e| e.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            rig.m.write(pool_record, &pool.to_bytes()).unwrap();
            let untouched: Vec<Vec<u8>> = (0..total as u64 * per).map(|row| rig.stored(&pool, row)).collect();
            let tokens: Vec<u32> = (0..len as u32).map(|i| 2_000 + i * 11 % 89).collect();
            let (mut p, mut turn) = (0usize, 0);
            while p < len as usize {
                let rows = [ROWS, 5, 1, 7][turn % 4].min(len as usize - p);
                let a = rig.window(flat_record, p as u64, &tokens[p..p + rows], None).unwrap();
                let b = rig.window(pool_record, p as u64, &tokens[p..p + rows], None).unwrap();
                same(&a, &b, &format!("{len} positions, assignment {kind}, window at {p}"));
                (p, turn) = (p + rows, turn + 1);
            }
            let mut written = vec![false; (total as u64 * per) as usize];
            for pos in 0..len {
                let row = map.row(pos).unwrap();
                assert!(rig.stored(&flat, pos) == rig.stored(&pool, row), "{len} positions, assignment {kind}: position {pos}");
                written[row as usize] = true;
            }
            for (row, before) in untouched.iter().enumerate() {
                assert!(written[row] || rig.stored(&pool, row as u64) == *before, "row {row} of the pool was written");
            }
            // In order a table changes no address: the pool's first rows are the arena's, byte for byte.
            assert!(kind != 0 || (0..len).all(|pos| map.row(pos).unwrap() == pos));
        }
    }

    #[test]
    fn two_slots_that_share_a_prefix_and_part_match_their_own_contiguous_runs() {
        // Pages of `1 << shift`; `shared` positions in common; the first slot is `ahead` positions further when
        // the second one forks. Where they part is inside a page, on a page boundary, or the first page.
        let mut seen = [0; 3];
        for (shift, shared, ahead) in [(2u32, 10usize, 3usize), (3, 13, 2), (3, 16, 5), (4, 5, 0), (0, 6, 2), (2, 12, 0), (3, 21, 11)] {
            let (per, rest) = (1u32 << shift, 19usize);
            let mut rng = Rng(shared as u64 * 77 + shift as u64);
            let mut rig = Rig::new(shared as u64);
            let capacity = (shared + ahead + rest + ROWS) as u64;
            let (flat_a, record_a) = rig.arena(&mut rng, capacity, capacity);
            let (flat_b, record_b) = rig.arena(&mut rng, capacity, capacity);
            let mut paged = Paged::new(&mut rig, &mut rng, per, 4 * capacity.div_ceil(per as u64) as u32, 3, capacity);
            let prefix: Vec<u32> = (0..shared as u32).map(|i| 500 + i).collect();
            let a: Vec<u32> = prefix.iter().copied().chain((0..(ahead + rest) as u32).map(|i| 2_000 + i)).collect();
            let b: Vec<u32> = prefix.iter().copied().chain((0..rest as u32).map(|i| 3_000 + i)).collect();
            let what = format!("pages of {per}, {shared} shared, {ahead} ahead");

            // The first conversation, as far as it is when the second arrives. The contiguous run of the second
            // computes the prefix itself.
            let mut at = [0usize; 2];
            while at[0] < shared + ahead {
                let rows = 3.min(shared + ahead - at[0]);
                let flat = rig.window(record_a, at[0] as u64, &a[at[0]..at[0] + rows], None).unwrap();
                same(&flat, &paged.window(&mut rig, 0, &a[at[0]..at[0] + rows], rows, false), &what);
                at[0] += rows;
            }
            while at[1] < shared {
                let rows = 4.min(shared - at[1]);
                rig.window(record_b, at[1] as u64, &b[at[1]..at[1] + rows], None).unwrap();
                at[1] += rows;
            }

            // The prefix is published, and the second slot takes it: no page is copied, none is taken.
            let free = paged.pool.free_pages();
            let published = paged.pool.publish_prefix(0, shared as u64).unwrap();
            paged.pool.share_prefix(published, 1).unwrap();
            paged.pool.fork_slot(0, 2, shared as u64).unwrap();
            assert_eq!((paged.pool.free_pages(), paged.pool.page_table_slice(1).unwrap()), (free, paged.pool.prefix_pages(published).unwrap()));
            let pages: Vec<u32> = paged.pool.prefix_pages(published).unwrap().to_vec();
            let frozen: Vec<Vec<u8>> = pages.iter().map(|&phys| paged.page(&rig, phys)).collect();
            paged.pool.release_slot(2).unwrap();

            // Both go on, a window each in turn, each in a page of its own where the prefix ends inside one.
            let copies = paged.pool.stats().cow_copies;
            let (mut turn, mut rng) = (0, Rng(what.len() as u64));
            while at[0] < a.len() || at[1] < b.len() {
                let i = turn % 2;
                let (tokens, record, slot) = if i == 0 { (&a, record_a, 0) } else { (&b, record_b, 1) };
                let rows = (1 + rng.below(4) as usize).min(tokens.len() - at[i]);
                if rows > 0 {
                    let flat = rig.window(record, at[i] as u64, &tokens[at[i]..at[i] + rows], None).unwrap();
                    same(&flat, &paged.window(&mut rig, slot, &tokens[at[i]..at[i] + rows], rows, turn % 3 == 0), &format!("{what}, slot {slot} at {}", at[i]));
                    at[i] += rows;
                }
                turn += 1;
            }
            // A copy for each slot whose next row lay in a page of the prefix: the second slot where the prefix ends
            // inside a page, the first where it had not left that page yet. None where the prefix ends with a page.
            let inside = shared as u32 % per != 0;
            let first_still_there = ((shared + ahead) as u32 >> shift) < (shared as u32).div_ceil(per);
            assert_eq!(paged.pool.stats().cow_copies - copies, inside as u64 + first_still_there as u64, "{what}");
            seen[inside as usize + first_still_there as usize] += 1;

            // Each slot holds its conversation's rows, byte for byte, and they share the pages before the one they
            // part in.
            for (slot, flat, tokens) in [(0, &flat_a, &a), (1, &flat_b, &b)] {
                assert_eq!(paged.pool.slot_len(slot), Ok(tokens.len() as u64));
                for pos in 0..tokens.len() as u64 {
                    assert!(paged.stored(&rig, slot, pos) == rig.stored(flat, pos), "{what}: slot {slot}, position {pos}");
                }
            }
            let (ta, tb) = (paged.pool.page_table_slice(0).unwrap(), paged.pool.page_table_slice(1).unwrap());
            let whole = (shared as u32 / per) as usize;
            assert_eq!(ta[..whole], tb[..whole], "{what}");
            assert!(ta[whole..].iter().all(|page| !tb[whole..].contains(page)), "{what}: {ta:?} {tb:?}");
            // What was published is what it was: every byte of its pages, and so the rows of the prefix.
            for (&phys, before) in pages.iter().zip(&frozen) {
                assert!(paged.page(&rig, phys) == *before, "{what}: page {phys} of the published prefix changed");
            }
            let map = PageMap { table: &pages, page_shift: shift };
            for pos in 0..shared as u64 {
                assert!(rig.stored(&paged.view, map.row(pos).unwrap()) == rig.stored(&flat_b, pos), "{what}: published position {pos}");
            }
            paged.pool.unpublish_prefix(published).unwrap();
            paged.pool.check();
        }
        assert!(seen.iter().all(|&n| n >= 2), "cases with no copy, one and two: {seen:?}");
    }

    #[test]
    fn refused_drafts_and_the_tokens_that_come_instead_match_the_contiguous_run() {
        let mut crossed = 0;
        for (shift, eager) in [(2u32, true), (2, false), (3, true), (3, false), (0, true), (1, false)] {
            let (per, len) = (1u32 << shift, 44usize);
            let mut rng = Rng(shift as u64 * 3 + eager as u64);
            let mut rig = Rig::new(91 + shift as u64);
            let capacity = (len + ROWS) as u64;
            let (drafted, drafted_record) = rig.arena(&mut rng, capacity, capacity);
            let (clean, clean_record) = rig.arena(&mut rng, capacity, capacity);
            let mut paged = Paged::new(&mut rig, &mut rng, per, 3 * capacity.div_ceil(per as u64) as u32, 2, capacity);
            let tokens: Vec<u32> = (0..len as u32).map(|i| 100 + i * 3).collect();
            let what = format!("pages of {per}, eager {eager}");
            // Without drafts, a row at a time: what every position's row has to be.
            let alone: Vec<Vec<u8>> = (0..len).map(|p| rig.window(clean_record, p as u64, &tokens[p..p + 1], None).unwrap().remove(0)).collect();

            let mut p = 0;
            while p < len {
                // The row of the last token, and drafts of which the first `accepted` are right.
                let drafts = (rng.below(ROWS as u64) as usize).min(len - 1 - p);
                let accepted = rng.below(drafts as u64 + 1) as usize;
                let window: Vec<u32> = (0..=drafts).map(|r| if r <= accepted { tokens[p + r] } else { tokens[p + r] ^ 0x4000 }).collect();
                let pages_before = paged.pool.slot_pages(0).unwrap();
                let flat = rig.window(drafted_record, p as u64, &window, None).unwrap();
                let through = paged.window(&mut rig, 0, &window, 1 + accepted, eager);
                same(&flat, &through, &format!("{what}, window at {p} of {} rows", 1 + drafts));
                // A row that stays is the row a request without drafts computes (G-X1).
                same(&alone[p..p + 1 + accepted], &through[..1 + accepted], &format!("{what}, rows kept at {p}"));
                let kept = (p + 1 + accepted) as u64;
                let behind = ((p + 1 + drafts) as u64).div_ceil(per as u64) - kept.div_ceil(per as u64);
                crossed += (behind > 0) as usize;
                // Eager: the pages of refused rows are free again. Otherwise they stay mapped, and the slot's alone.
                let mapped = paged.pool.slot_pages(0).unwrap() as u64;
                assert_eq!(
                    mapped,
                    kept.div_ceil(per as u64) + if eager { 0 } else { behind.max((pages_before as u64).saturating_sub(kept.div_ceil(per as u64))) },
                    "{what} at {p}"
                );
                assert_eq!(paged.pool.slot_len(0), Ok(kept));
                p += 1 + accepted;
                // Another slot takes pages and leaves its own bytes in them, and gives some back: the page that
                // the next window starts is not the one the refused rows were in.
                if rng.below(2) == 0 {
                    let phys = paged.pool.alloc_page(1).unwrap();
                    let (rows, per) = (phys as u64 * per as u64, per as u64);
                    for l in 0..LAYERS {
                        rig.m.write(paged.view.kv_rows[l] + rows * KVB, &rng.bytes((per * KVB) as usize)).unwrap();
                        rig.m.write(paged.view.index_keys[l] + rows * IKB, &rng.bytes((per * IKB) as usize)).unwrap();
                    }
                }
                if rng.below(3) == 0 {
                    paged.pool.release_slot(1).unwrap();
                }
            }
            // The committed rows are those of the run with drafts and of the run without, byte for byte.
            for pos in 0..len as u64 {
                let stored = paged.stored(&rig, 0, pos);
                assert!(stored == rig.stored(&drafted, pos) && stored == rig.stored(&clean, pos), "{what}: position {pos}");
            }
            paged.pool.check();
        }
        assert!(crossed > 20, "{crossed} windows whose refused rows started a page");
    }

    #[test]
    fn a_row_outside_what_is_mapped_is_refused_and_nothing_is_written_for_it() {
        let mut rng = Rng(5);
        let mut rig = Rig::new(5);
        let (pool, record) = rig.arena(&mut rng, 32, 12);
        let before: Vec<Vec<u8>> = (0..32).map(|row| rig.stored(&pool, row)).collect();
        let table = [3, UNMAPPED, 1];
        let map = PageMap { table: &table, page_shift: 2 };
        let refused = |r: Result<Vec<Vec<u8>>, BackendError>, why: &str| assert!(matches!(&r, Err(BackendError::Invalid(e)) if e.contains(why)), "{r:?}");
        // A page that is not mapped, the end of the table, the slot's capacity.
        refused(rig.window(record, 4, &[1], Some(&map)), "not mapped");
        refused(rig.window(record, 12, &[1], Some(&map)), "capacity");
        let short = PageMap { table: &table[..1], page_shift: 2 };
        refused(rig.window(record, 4, &[1], Some(&short)), "behind the slot's page table");
        assert!((0..32).all(|row| rig.stored(&pool, row) == before[row as usize]), "a refused row was written");
        // The rows before it in the window are written, as in the contiguous kernel, which stops at the capacity.
        refused(rig.window(record, 2, &[1, 2, 3], Some(&map)), "not mapped");
        let changed: Vec<u64> = (0..32).filter(|&row| rig.stored(&pool, row) != before[row as usize]).collect();
        assert_eq!(changed, [14, 15]);
        // K12 does not read a selected position whose page is gone.
        rig.window(record, 0, &[7, 8], Some(&map)).unwrap();
        let gone = PageMap { table: &[UNMAPPED, UNMAPPED, 1], page_shift: 2 };
        let attend = SpkSmqaArgs {
            qkv: rig.qkv,
            sel: rig.outputs[0],
            out: rig.outputs[3],
            slot: record,
            rows: 1,
            heads: QH as u32,
            head_dim: HD as u32,
            topk: TOPK as u32,
            ..Default::default()
        };
        assert!(smqa_attend_paged(&mut rig.m, &attend, &map).is_ok());
        assert!(matches!(smqa_attend_paged(&mut rig.m, &attend, &gone), Err(BackendError::Invalid(e)) if e.contains("not mapped")));
        assert!(smqa_attend_paged(&mut rig.m, &SpkSmqaArgs { kv_layer: LAYERS as u32, ..attend }, &map).is_err());
        assert!(smqa_attend_paged(&mut rig.m, &SpkSmqaArgs { slot: 0, ..attend }, &map).is_err());
    }
}

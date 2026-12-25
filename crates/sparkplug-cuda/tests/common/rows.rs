//! What the launches of the prefill passes write, row by row, under the request a row belongs to and its position
//! there: two runs that read a prompt in other passes, or beside other prompts, can then be held to each other.
//! It watches a backend from outside ([`InterposedBackend::after`](sparkplug_core::testing::InterposedBackend)).
#![allow(dead_code)]
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use sparkplug_core::backend::*;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
use sparkplug_core::testing::AfterLaunch;

/// A row of a buffer that a launch wrote.
type Row = Vec<u8>;

/// Whether the row at a position is kept.
pub type Keep = fn(u64) -> bool;

/// One buffer of one launch of the program, over all passes of a prompt.
#[derive(Default, Clone)]
pub struct Written {
    pub what: String,
    pub rows: BTreeMap<u64, Row>,
}

/// The rows of a prompt, buffer by buffer in the order of the program.
pub type Prompt = Vec<Written>;

#[derive(Default)]
pub struct Seen {
    /// By the slot's ring, in the order of arrival.
    pub prompts: Vec<(Dev, Prompt)>,
    /// The segments of each pass: the slot's ring, the first position, the rows.
    pub passes: Vec<Vec<(Dev, u64, u32)>>,
    pass: Option<Pass>,
    /// Of a pass of more than 1,200 rows, only those are kept (all, if there is none).
    pub keep: Option<Keep>,
    /// The passes are cut, with step programs of fewer rows between their parts, which are left out.
    pub cut: bool,
}

struct Pass {
    rows: u32,
    /// Rows the segments of the current mixer launch have covered.
    done: u32,
    segments: Vec<(Dev, u64, u32)>,
    /// The rows of each, by their place in the pass.
    buffers: Vec<(String, BTreeMap<u32, Row>)>,
    /// Those that a launch per segment writes, from here on in `buffers`.
    mixer: usize,
    states: Vec<(String, Dev, u64, Row)>,
}

fn read(b: &mut dyn Backend, at: Dev, bytes: u64) -> Row {
    let mut out = vec![0u8; bytes as usize];
    b.read(at, &mut out).unwrap();
    out
}

impl Seen {
    fn finish(&mut self) {
        let Some(p) = self.pass.take() else { return };
        if p.segments.is_empty() {
            return;
        }
        for &(slot, start, rows) in &p.segments {
            if !self.prompts.iter().any(|q| q.0 == slot) {
                self.prompts.push((slot, vec![]));
            }
            let first: u32 = p.segments.iter().take_while(|s| s.0 != slot).map(|s| s.2).sum();
            let prompt = &mut self.prompts.iter_mut().find(|q| q.0 == slot).unwrap().1;
            for (i, (what, written)) in p.buffers.iter().enumerate() {
                if prompt.len() <= i {
                    prompt.push(Written { what: what.clone(), ..Default::default() });
                }
                assert_eq!(prompt[i].what, *what, "every pass runs the same program");
                for r in 0..rows as usize {
                    let at = start + r as u64;
                    if let Some(row) = written.get(&(first + r as u32)) {
                        prompt[i].rows.insert(at, row.clone());
                    }
                }
            }
            for (n, (what, _, end, state)) in p.states.iter().filter(|s| s.1 == slot).enumerate() {
                let i = p.buffers.len() + n;
                if prompt.len() <= i {
                    prompt.push(Written { what: what.clone(), ..Default::default() });
                }
                prompt[i].rows.insert(*end, state.clone());
            }
        }
        self.passes.push(p.segments);
    }

    /// Whether a launch while a pass is under way is one of a step program.
    fn of_a_step(&self, call: &KernelCall<'_>) -> bool {
        let Some(p) = &self.pass else { return false };
        match call {
            KernelCall::EmbedGather(a) => a.plain != 0 || a.ids == 0,
            KernelCall::ResidNorm(a) => a.rows != p.rows,
            KernelCall::RouterTopk(a) => a.rows != p.rows,
            KernelCall::Mxfp4Moe(a) => a.rows != p.rows,
            // A step's mixers have a control block.
            KernelCall::DsaIndex(a) => a.ctl != 0,
            KernelCall::SmqaAttend(a) => a.ctl != 0,
            KernelCall::LinearPrefill(a) => a.rows != p.rows,
            KernelCall::W25Prefill(_) | KernelCall::GdpPrefill(_) => false,
            _ => true,
        }
    }

    fn see(&mut self, call: &KernelCall<'_>, b: &mut dyn Backend) {
        if self.cut && self.of_a_step(call) {
            return;
        }
        if let KernelCall::EmbedGather(a) = call {
            if a.plain == 0 {
                self.finish();
                if a.ids != 0 {
                    self.pass = Some(Pass { rows: a.rows, done: 0, segments: vec![], buffers: vec![], mixer: 0, states: vec![] });
                }
            }
        }
        let Some(p) = &mut self.pass else { return };
        let d = |d: u32| d as u64 * 2;
        // (buffer, bytes of a row), the slot, the first position, rows.
        let mut out: Vec<(&str, Dev, u64)> = vec![];
        let mut segment = None;
        let rows = match call {
            KernelCall::EmbedGather(a) if a.plain == 0 => {
                out.push(("streams", a.streams, 3 * d(a.d_model)));
                a.rows
            }
            KernelCall::ResidNorm(a) if a.ops & (SPK_RN_PLAIN | SPK_RN_TAP) == 0 => {
                if a.ops & SPK_RN_WRITE != 0 {
                    out.push(("streams", a.streams, 3 * d(a.d_model)));
                }
                out.push(("out_a", a.out_a, d(a.d_model)));
                if a.ops & SPK_RN_READ_B != 0 {
                    out.push(("out_b", a.out_b, d(a.d_model)));
                }
                a.rows
            }
            KernelCall::LinearPrefill(a) => {
                out.push(("y", a.y, a.w.n as u64 * if a.epilogue == SPK_EPI_F32 { 4 } else { 2 }));
                a.rows
            }
            KernelCall::RouterTopk(a) => {
                out.push(("logits", a.logits, a.gate.n as u64 * 4));
                out.push(("ids", a.ids, a.top_k as u64 * 4));
                out.push(("weights", a.weights, a.top_k as u64 * 4));
                a.rows
            }
            KernelCall::W25Prefill(a) | KernelCall::Mxfp4Moe(a) => {
                out.push(("y", a.y, a.experts.k as u64 * a.top_k as u64 * 4));
                out.push(("out", a.out, d(a.experts.k)));
                a.rows
            }
            KernelCall::GdpPrefill(a) => {
                out.push(("out", a.out, d(a.heads * a.value_dim)));
                segment = Some((a.slot, a.start_position));
                a.rows
            }
            KernelCall::DsaIndex(a) => {
                if a.ops & SPK_DSA_APPEND != 0 {
                    out.push(("head_w", a.head_w, a.idx_heads as u64 * 4));
                    out.push(("x_ln", a.x_ln, d(a.wk_wp.k)));
                    let slot = SpkSlotView::from_bytes(&read(b, a.slot, SpkSlotView::BYTES as u64));
                    let (kv, key) = (kv_row_bytes(a.head_dim) as u64, index_key_bytes(a.idx_dim) as u64);
                    out.push(("KV rows", slot.kv_rows[a.kv_layer as usize] + a.start_position * kv, kv));
                    out.push(("indexer keys", slot.index_keys[a.kv_layer as usize] + a.start_position * key, key));
                } else {
                    out.push(("selection", a.sel, a.topk as u64 * 4));
                }
                segment = Some((a.slot, a.start_position));
                a.rows
            }
            KernelCall::SmqaAttend(a) => {
                out.push(("out", a.out, d(a.heads * a.head_dim)));
                // K12 is not told the position: it is that of the segment.
                let first = p.done;
                let known = p.segments.iter().scan(0, |at, s| Some((std::mem::replace(at, *at + s.2), s))).find(|s| s.0 == first);
                segment = Some((a.slot, known.expect("K11 comes before K12").1 .1));
                a.rows
            }
            // Taps of the trunk for the drafter.
            KernelCall::ResidNorm(_) => return,
            // The drafter's rows: what it proposes is verified, and it changes no token.
            _ => return self.finish(),
        };
        let what = |name: &str| format!("{} {name}", call.family());
        if let Some((slot, start)) = segment {
            let slot = SpkSlotView::from_bytes(&read(b, slot, SpkSlotView::BYTES as u64));
            if p.done == 0 {
                p.mixer = p.buffers.len();
                p.buffers.extend(out.iter().map(|o| (what(o.0), BTreeMap::new())));
            }
            if p.segments.iter().map(|s| s.2).sum::<u32>() < p.rows {
                p.segments.push((slot.ring, start, rows));
            }
            if let KernelCall::GdpPrefill(a) = call {
                let channels = a.heads * (a.key_dim + a.householder * (a.key_dim + a.value_dim));
                let bytes = (a.heads * a.value_dim * a.key_dim * 4 + channels * 3 * 2) as u64;
                let at = slot.ring + (a.ring_out % slot.ring_entries) as u64 * slot.recurrent_bytes + a.ring_offset;
                let state = read(b, at, bytes);
                p.states.push((format!("K10 state of the mixer at {}", a.ring_offset), slot.ring, start + rows as u64, state));
            }
        } else {
            if rows != p.rows {
                return self.finish();
            }
            p.mixer = p.buffers.len();
            p.buffers.extend(out.iter().map(|o| (what(o.0), BTreeMap::new())));
        }
        // Where the rows of this launch are in the pass, and which are kept; before the first mixer it is not known whose
        // they are, and all of them are read.
        let from = if segment.is_some() { p.done } else { 0 };
        let known = p.segments.iter().map(|s| s.2).sum::<u32>() >= from + rows;
        let position = |row: u32| {
            p.segments.iter().scan(0, |at, s| Some((std::mem::replace(at, *at + s.2), s))).find(|(at, s)| row < at + s.2).map(|(at, s)| s.1 + (row - at) as u64)
        };
        let kept = |row: u32| p.rows <= 1200 || !known || self.keep.is_none_or(|k| position(row).is_some_and(k));
        let wanted: Vec<u32> = (from..from + rows).filter(|&row| kept(row)).collect();
        for (i, &(_, at, bytes)) in out.iter().enumerate() {
            for run in wanted.chunk_by(|a, b| a + 1 == *b) {
                let written = read(b, at + (run[0] - from) as u64 * bytes, bytes * run.len() as u64);
                p.buffers[p.mixer + i].1.extend(run.iter().copied().zip(written.chunks_exact(bytes as usize).map(|r| r.to_vec())));
            }
        }
        if segment.is_some() {
            p.done = (p.done + rows) % p.rows;
        }
    }
}

/// Watches a backend, up to [`done`].
pub fn watch(keep: Option<Keep>) -> (Arc<Mutex<Seen>>, AfterLaunch) {
    let seen = Arc::new(Mutex::new(Seen { keep, ..Default::default() }));
    let s = seen.clone();
    (seen, Box::new(move |call, b| s.lock().unwrap().see(call, b)))
}

/// What was seen, with the last pass, once the engine is idle.
pub fn done(seen: &Mutex<Seen>) -> Seen {
    let mut s = seen.lock().unwrap();
    s.finish();
    let (keep, cut) = (s.keep, s.cut);
    std::mem::replace(&mut *s, Seen { keep, cut, ..Default::default() })
}

/// The buffers in which `a` and `b` differ at a position that both have, with the positions, in the program's order.
pub fn differences(a: &Prompt, b: &Prompt) -> Vec<(usize, String, Vec<u64>)> {
    assert_eq!(a.len(), b.len(), "two programs");
    let differ = |(i, (x, y)): (usize, (&Written, &Written))| {
        assert_eq!(x.what, y.what);
        let at: Vec<u64> = x.rows.iter().filter(|(at, row)| y.rows.get(at).is_some_and(|r| r != *row)).map(|r| *r.0).collect();
        (!at.is_empty()).then(|| (i, x.what.clone(), at))
    };
    a.iter().zip(b).enumerate().filter_map(differ).collect()
}

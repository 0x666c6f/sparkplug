//! The gate of a fork (ADR-013 §3.2): whether its two lanes may run at the same time.
//!
//! [`Backend::fork`] takes the program's word that the lanes touch disjoint memory. Nothing on the
//! device checks it, and a race would show as a token that differs now and then. So where the lanes can run
//! at the same time ([`Backend::lanes_overlap`]), a program first takes down what each of them launches
//! ([`Fork::record`]). If [`Fork::check`] finds nothing against it, the program launches them as the lanes of
//! a fork ([`launch`]), and else in its one-stream order.
//!
//! - [`touches`]: what one launcher call reads and writes, by address.
//! - [`ir`]: a step program as stream capture records it, with event records and waits.
//! - [`mod@validate`]: what makes such a program correct.
use std::fmt;
use std::mem::offset_of;

use super::*;
use crate::geometry::GroupsLayout;

pub mod ir;
pub mod validate;

use ir::{Node, Program, Range, ResId, ORIGIN};
use validate::validate;

/// The resources of a lowered [`Fork`]. All device memory is one, at its addresses: two buffers that
/// share bytes are found by where they are, whatever they are called.
pub const MEMORY: ResId = 0;
/// What the slot records point to (KV rows, index keys, state rings), as a whole. It lies in allocations of
/// its own, at addresses that only the device reads.
pub const STATE: ResId = 1;

/// The byte ranges of one launch.
struct Touches(Node);

impl Touches {
    /// A null argument is one the launch does without.
    fn span(at: Dev, bytes: u64) -> Option<Range> {
        (at != 0 && bytes != 0).then(|| Range { res: MEMORY, start: at, end: at + bytes })
    }
    fn read(&mut self, at: Dev, bytes: u64) {
        self.0.reads.extend(Self::span(at, bytes));
    }
    fn write(&mut self, at: Dev, bytes: u64) {
        self.0.writes.extend(Self::span(at, bytes));
    }
    fn update(&mut self, at: Dev, bytes: u64) {
        self.read(at, bytes);
        self.write(at, bytes);
    }
    /// One field of the control block of each entry.
    fn update_field(&mut self, ctl: Dev, entries: u32, offset: usize) {
        if ctl != 0 {
            (0..entries as u64).for_each(|b| self.update(ctl + b * SpkStepCtl::BYTES as u64 + offset as u64, 4));
        }
    }
    /// The control block of each entry, for the kernels that may read any of it but the count of active
    /// routes: K05 may be adding to that on the other lane.
    fn read_controls(&mut self, ctl: Dev, entries: u32) {
        let count = offset_of!(SpkStepCtl, active_routes) as u64;
        if ctl != 0 {
            for at in (0..entries as u64).map(|b| ctl + b * SpkStepCtl::BYTES as u64) {
                self.read(at, count);
                self.read(at + count + 4, SpkStepCtl::BYTES as u64 - count - 4);
            }
        }
    }
    /// The slot record of each entry, and the state behind it.
    fn state(&mut self, slot: Dev, entries: u32, writes: bool) {
        self.read(slot, entries as u64 * SpkSlotView::BYTES as u64);
        let all = Range { res: STATE, start: 0, end: Dev::MAX };
        self.0.reads.push(all);
        if writes {
            self.0.writes.push(all);
        }
    }
}

/// What a launch reads of the memory it finds, and what it writes. `None` for a call that may not run
/// beside another: a family, or an option of one, that is not in this table, or a family whose launcher
/// keeps scratch that both lanes would share (K13, K14).
///
/// The arguments are taken apart without `..`: one that is added does not compile until it is named here,
/// and if it is an address, the table has to say what the kernel does there. `crates/sparkplug-models`
/// holds the table to the reference kernels; what the CUDA kernels alone touch (`records` of K09,
/// `scores` of K11, `parts` of K12, `flags_out`) was read off their sources.
pub fn touches(call: &KernelCall<'_>) -> Option<Node> {
    let every_row = |row_sel: u32| (row_sel == SPK_ROWS_ALL).then_some(());
    let entries = |rows: u32, entry_rows: u32| entry_count(rows, entry_rows).ok();
    let mut t = Touches(Node::new(call.family(), call.family()));
    match *call {
        KernelCall::ResidNorm(a) => {
            #[rustfmt::skip]
            let SpkResidNormArgs { streams, update, out_a, out_b, plain_in, weight_a, weight_b, ops, rows, d_model,
                write_gain: _, retain: _, read_a: _, read_b: _, eps: _ } = *a;
            let row = d_model as u64 * 2;
            let all = rows as u64 * row;
            let on = |op: u32| ops & op != 0;
            if on(SPK_RN_PLAIN) {
                if ops & !(SPK_RN_PLAIN | SPK_RN_PAIR) != 0 {
                    return None;
                }
                t.read(plain_in, all);
                t.read(weight_a, row);
                if on(SPK_RN_PAIR) {
                    t.read(update, all);
                    t.read(weight_b, row);
                }
                t.write(out_a, if on(SPK_RN_PAIR) { 2 * all } else { all });
            } else {
                if ops & !(SPK_RN_WRITE | SPK_RN_SUM | SPK_RN_READ_A | SPK_RN_READ_B) != 0 {
                    return None;
                }
                t.read(streams, 3 * all);
                if on(SPK_RN_WRITE) {
                    t.write(streams, 3 * all);
                    t.read(update, all);
                }
                if on(SPK_RN_SUM) {
                    t.read(plain_in, 2 * all);
                }
                if on(SPK_RN_READ_A) {
                    t.read(weight_a, row);
                    t.write(out_a, all);
                }
                if on(SPK_RN_READ_B) {
                    t.read(weight_b, row);
                    t.write(out_b, all);
                }
            }
        }
        KernelCall::LinearDecode(a) => {
            #[rustfmt::skip]
            let SpkLinearArgs { w, x, y, add, epilogue, rows, row_sel,
                ctl: _, wht_sign_mask: _, clamp: _, ksplit: _, reserved: _ } = *a;
            every_row(row_sel)?;
            let (wide, tall) = (rows as u64 * w.k as u64, rows as u64 * w.n as u64);
            t.read(w.dev, w.bytes);
            t.read(x, wide * 2);
            let stored = match epilogue {
                SPK_EPI_NONE | SPK_EPI_CLAMPED_RELU2_BF16 | SPK_EPI_WHT64_HALF | SPK_EPI_HALF => 2,
                SPK_EPI_ADD_BF16 => {
                    t.read(add, tall * 2);
                    2
                }
                SPK_EPI_F32 => 4,
                _ => return None,
            };
            t.write(y, tall * stored);
        }
        KernelCall::RouterTopk(a) => {
            #[rustfmt::skip]
            let SpkRouterArgs { gate, bias, x, logits_in, logits, ids, weights, groups, ctl, top_k, rows, row_sel, entry_rows,
                routed_scale: _, cum_mass: _, min_k: _, prune: _, group_width: _, reserved: _ } = *a;
            every_row(row_sel)?;
            let (scores, routes) = (rows as u64 * gate.n as u64, rows as u64 * top_k as u64);
            if logits_in == 0 {
                t.read(gate.dev, gate.bytes);
                t.read(x, rows as u64 * gate.k as u64 * 2);
            }
            t.read(logits_in, scores * 4);
            t.read(bias, gate.n as u64 * 4);
            t.write(logits, scores * 4);
            t.write(ids, routes * 4);
            t.write(weights, routes * 4);
            t.write(groups, GroupsLayout::new(gate.n, rows, top_k).bytes());
            // An atomic add.
            t.update_field(ctl, entries(rows, entry_rows)?, offset_of!(SpkStepCtl, active_routes));
        }
        KernelCall::W25Decode(a) | KernelCall::Mxfp4Moe(a) => {
            #[rustfmt::skip]
            let SpkExpertArgs { experts, a: latent, groups, h, y, out, latent_norm_weight, rows, flags, top_k,
                eps: _, clamp: _, chunk_rows: _ } = *a;
            // Only K07 has a ring for an `h` with fewer slots.
            if !a.h_has_every_slot() || flags & !1 != 0 {
                return None;
            }
            let count = experts.bytes.checked_div(experts.stride_bytes)?;
            let (hidden, width, routes) = (experts.n as u64, experts.k as u64, rows as u64 * top_k as u64);
            t.read(experts.dev, experts.bytes);
            if matches!(call, KernelCall::Mxfp4Moe(_)) {
                // S2 planes in the place of the W1 scales, or beside the tensor.
                t.read(experts.aux, count * experts.sub_offsets[2].saturating_sub(experts.sub_offsets[1]));
            }
            t.read(latent, rows as u64 * width * 2);
            t.read(groups, GroupsLayout::new(count as u32, rows, top_k).bytes());
            t.write(h, routes * hidden * 2);
            t.write(y, routes * width * 4);
            if flags & 1 == 0 {
                t.read(latent_norm_weight, width * 2);
                t.write(out, rows as u64 * width * 2);
            }
        }
        KernelCall::GdpDecode(a) => {
            #[rustfmt::skip]
            let SpkGdpDecodeArgs { u, x, out, decay_beta, conv, decay_params, o_norm_weight, ctl, slot, rows,
                heads, key_dim, value_dim, householder, flags, d_model, records, entry_rows,
                ring_offset: _, reserved: _, reserved2: _ } = *a;
            if flags & !SPK_GDP_FACTOR_COMMIT != 0 {
                return None;
            }
            let g = GdpGeom { heads, key_dim, value_dim, householder };
            let (r, d, entries) = (rows as u64, d_model as u64, entries(rows, entry_rows)?);
            t.read(u, r * (g.conv_channels() + g.o_dim()) as u64 * 2);
            t.read(x, r * d * 2);
            t.read(decay_beta, (heads * (1 + householder)) as u64 * d * 2);
            t.read(conv, g.conv_channels() as u64 * 4 * 2);
            t.read(decay_params, heads as u64 * 2 * 2);
            t.read(o_norm_weight, g.o_dim() as u64 * 2);
            t.write(out, r * g.o_dim() as u64 * 2);
            t.write(records, r * g.record_bytes());
            t.read_controls(ctl, entries);
            // An atomic or, on a fault.
            t.update_field(ctl, entries, offset_of!(SpkStepCtl, flags_out));
            t.state(slot, entries, true);
        }
        KernelCall::DsaIndex(a) => {
            #[rustfmt::skip]
            let SpkDsaIndexArgs { qkv, x, q_idx, wk_wp, q_norm, k_norm, head_w, x_ln, sel, ctl, slot, ops, rows, topk,
                row_sel, q_heads, head_dim, idx_heads, idx_dim, scores, scores_stride, scores_rows, entry_rows,
                start_position: _, kv_layer: _, from_ctl: _, reserved: _ } = *a;
            every_row(row_sel)?;
            if ops & !(SPK_DSA_APPEND | SPK_DSA_TOPK | SPK_DSA_PACKED_NORMS) != 0 {
                return None;
            }
            let (r, d, entries) = (rows as u64, wk_wp.k as u64, entries(rows, entry_rows)?);
            t.read_controls(ctl, entries);
            t.state(slot, entries, ops & SPK_DSA_APPEND != 0);
            if ops & SPK_DSA_APPEND != 0 {
                // Each norm is a weight and a bias, one after the other or packed beside the other norm's.
                let norm = |width: u64| 2 * (width + if ops & SPK_DSA_PACKED_NORMS != 0 { d + idx_dim as u64 } else { width });
                t.read(wk_wp.dev, wk_wp.bytes);
                t.read(q_norm, norm(d));
                t.read(k_norm, norm(idx_dim as u64));
                t.read(qkv, r * ((q_heads + 2) * head_dim) as u64 * 2);
                t.read(x, r * d * 2);
                t.write(head_w, r * idx_heads as u64 * 4);
                t.write(x_ln, r * d * 2);
            }
            if ops & SPK_DSA_TOPK != 0 {
                t.read(q_idx, r * (idx_heads * idx_dim) as u64 * 2);
                t.read(head_w, r * idx_heads as u64 * 4);
                t.write(sel, r * topk as u64 * 4);
            }
            t.write(scores, scores_rows as u64 * scores_stride as u64 * 4);
        }
        KernelCall::SmqaAttend(a) => {
            #[rustfmt::skip]
            let SpkSmqaArgs { qkv, sel, out, ctl, slot, rows, heads, head_dim, topk, row_sel, parts, parts_floats, entry_rows,
                kv_layer: _ } = *a;
            every_row(row_sel)?;
            let (r, entries) = (rows as u64, entries(rows, entry_rows)?);
            t.read_controls(ctl, entries);
            t.state(slot, entries, false);
            t.read(qkv, r * ((heads + 2) * head_dim) as u64 * 2);
            t.read(sel, r * topk as u64 * 4);
            t.write(out, r * (heads * head_dim) as u64 * 2);
            t.write(parts, parts_floats as u64 * 4);
        }
        KernelCall::EmbedGather(_)
        | KernelCall::LinearPrefill(_)
        | KernelCall::W25Prefill(_)
        | KernelCall::GdpPrefill(_)
        | KernelCall::HeadScreen(_)
        | KernelCall::SampleVerify(_) => return None,
    }
    Some(t.0)
}

/// Why the lanes of a fork may not run at the same time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// [`touches`] does not know a call of this family.
    Unknown(&'static str),
    /// What [`mod@validate`] found, in words.
    Unsafe(Vec<String>),
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refused::Unknown(family) => write!(f, "what this call of {family} reads and writes is not known"),
            Refused::Unsafe(found) => f.write_str(&found.join("; ")),
        }
    }
}

/// What the two lanes of a fork launch, each in its own order.
#[derive(Debug, Clone, Default)]
pub struct Fork {
    pub side: Vec<OwnedCall>,
    pub origin: Vec<OwnedCall>,
}

impl Fork {
    /// Takes down what `side` and `origin` launch, on a backend of capabilities `caps` that runs
    /// nothing. A lane only launches: anything else it asks of the backend is an error.
    pub fn record<E>(
        caps: &DeviceCaps,
        side: impl FnOnce(&mut dyn Backend) -> Result<(), E>,
        origin: impl FnOnce(&mut dyn Backend) -> Result<(), E>,
    ) -> Result<Fork, E> {
        let mut lanes = [Paper { caps, calls: vec![] }, Paper { caps, calls: vec![] }];
        side(&mut lanes[0])?;
        origin(&mut lanes[1])?;
        let [side, origin] = lanes.map(|l| l.calls);
        Ok(Fork { side, origin })
    }

    /// The region as stream capture records it: the side waits for the origin, the lanes launch, the
    /// origin waits for the side.
    pub fn lower(&self) -> Result<Program, Refused> {
        let mut p = Program::new();
        let resources = (p.resource("memory", Dev::MAX), p.resource("state", Dev::MAX));
        debug_assert_eq!(resources, (MEMORY, STATE));
        let side = p.stream();
        p.edge(ORIGIN, side);
        for (stream, lane, calls) in [(side, "side", &self.side), (ORIGIN, "origin", &self.origin)] {
            for c in calls {
                let node = touches(&c.as_call()).ok_or(Refused::Unknown(c.family()))?;
                p.launch(stream, Node { name: format!("the {lane}'s {}", c.family()), ..node });
            }
        }
        p.edge(side, ORIGIN);
        Ok(p)
    }

    /// Whether the lanes may run at the same time: [`validate`](validate::validate) on what
    /// [`Fork::lower`] gives.
    pub fn check(&self) -> Result<(), Refused> {
        let p = self.lower()?;
        let found = validate(&p).violations;
        if found.is_empty() {
            return Ok(());
        }
        Err(Refused::Unsafe(found.iter().map(|v| v.explain(&p)).collect()))
    }
}

/// Launches `side` and `origin` as the lanes of a fork: fork, side, origin, join. A fork that was opened is
/// joined even when a lane fails, so that what follows on `sink` is ordered behind both; the error is the
/// lane's.
pub fn launch<E: From<BackendError>>(
    sink: &mut dyn Backend,
    side: impl FnOnce(&mut dyn Backend) -> Result<(), E>,
    origin: impl FnOnce(&mut dyn Backend) -> Result<(), E>,
) -> Result<(), E> {
    sink.fork()?;
    let beside = sink.lane(true).map_err(E::from).and_then(|()| side(sink));
    let ran = beside.and_then(|()| Ok(sink.lane(false)?)).and_then(|()| origin(sink));
    let joined = sink.join();
    ran?;
    Ok(joined?)
}

/// The backend [`Fork::record`] shows a lane.
struct Paper<'a> {
    caps: &'a DeviceCaps,
    calls: Vec<OwnedCall>,
}

fn only_launches<T>(what: &str) -> Result<T, BackendError> {
    Err(BackendError::Invalid(format!("{what} inside a lane, which only launches")))
}

impl Backend for Paper<'_> {
    fn caps(&self) -> &DeviceCaps {
        self.caps
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        self.calls.push(OwnedCall::of(call));
        Ok(())
    }
    fn alloc(&mut self, _: u64, _: MemClass) -> Result<Buf, BackendError> {
        only_launches("an allocation")
    }
    fn free(&mut self, _: Buf) {}
    fn adopt(&mut self, _: HostRegion, _: bool) -> Result<Dev, BackendError> {
        only_launches("an adoption")
    }
    fn copy(&mut self, _: BufSlice, _: BufSlice) -> Result<(), BackendError> {
        only_launches("a copy")
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        only_launches("a capture")
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        only_launches("the end of a capture")
    }
    fn run_graph(&mut self, _: GraphId) -> Result<(), BackendError> {
        only_launches("a graph")
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        only_launches("a wait")
    }
    fn write(&mut self, _: Dev, _: &[u8]) -> Result<(), BackendError> {
        only_launches("a write")
    }
    fn read(&mut self, _: Dev, _: &mut [u8]) -> Result<(), BackendError> {
        only_launches("a read")
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        only_launches("a fork")
    }
    fn lane(&mut self, _: bool) -> Result<(), BackendError> {
        only_launches("a lane")
    }
    fn join(&mut self) -> Result<(), BackendError> {
        only_launches("a join")
    }
}

#[cfg(test)]
mod tests;

//! The trunk's MoE blocks as a step program: the launches `HybridArch::trunk` and `HybridArch::moe`
//! emit (crates/sparkplug-models/src/hybrid.rs), the scratch buffers of `HybridArch::scratch_plan`
//! sized for `rows`, and the `SpkStepCtl` fields each kernel touches (the CUDA sources):
//!
//! | launch | reads | writes |
//! |---|---|---|
//! | K02, mixer read ‖ shortcut read | `streams`, `upd` | `streams`, `xa`, `xb` |
//! | GDP: K03 `wqkv_gate`, K09, K03 `o_proj` | `xa`, state; ctl inputs and `ctl.commit_row` | `gdp_u`, `gdp_o`, `gdp_rec`, state, `upd`; `ctl.flags_out` (K09 `atomicOr` on a fault) |
//! | DSA: K03 `qkv`, K11 append, K03 `wq_b`, K11 top-k, K12, K03 `o_proj` | `xa`, KV, index keys; ctl inputs | `qkv` … `attn`, KV, index keys, `upd`; scratch: `idx_scores` (both K11), `attn_parts` (K12) |
//! | K02, FFN read | `streams`, `upd` | `streams`, `xa` |
//! | K05 `k_router_gate` | `xb` | `router_logits`; of more than 8 rows in a batch, the counters in `groups` |
//! | K05 `k_router_select` | `router_logits` | `route_ids`, `route_w`, `groups`; `ctl.active_routes` (`atomicAdd`) |
//! | K03 `latent_down` | `xb` | `lat_a` |
//! | K06 W1 (without PDL for more than one row, as W2: `spk_launch_alone`) | `lat_a`, `groups` | `moe_h`; `moe_y`, a mark in each slot |
//! | K06 W2 | `moe_h`, `groups` | `moe_y`, the slots that have a route |
//! | K06 `k_expert_reduce` (slot sum, latent norm) | `moe_y` | `lat_out`; `moe_y`, zeros in the slots still marked |
//! | K03 `latent_up` | `lat_out` | `lat_up` |
//! | K03 `shared_w1` | `xa` | `shared_h` |
//! | K03 `shared_w2`, epilogue `+ lat_up` | `shared_h`, `lat_up` | `upd` |
//! | the same in a dual-stream step: no sum, f32 | `shared_h` | `shared_y` |
//! | K02 behind such a block | `streams`, `shared_y`, `lat_up` | `streams`, `xa`, `xb` |
//! | K02 behind the last block ([`trunk`]) | `streams`, `upd` or `shared_y`, `lat_up` | `streams`, `fin` |
//!
//! K09, K11 and K12 also read the slot records. The weights are in no range: no kernel writes one.
//!
//! A step may be of several slots ([`Dims::entries`]), each with rows, state and a control block of its own. K05 and K09 then
//! find an entry's words in the entry's block.
//!
//! The routed path (K05 … `latent_up`) reads only `xb`, which the block's first K02 writes, so it
//! can run beside the mixer and the shared expert. What has to wait for it is whoever adds the two
//! halves ([`Sum`]). [`Split::DUAL`] is what hybrid.rs emits: the K02 behind the block adds them, so the
//! whole shared expert runs beside the routed path and the side stream rejoins behind it.
//! [`Split::EPILOGUE`] is the split ADR-013 §3.1 began with, and the reference engine's (`spark.cu` v7
//! `model.cu`: fork after its `dual_read_rmsnorm`, routed MoE on `gdp_stream_`, join before the block's
//! write): `shared_w2` adds `lat_up` in its epilogue, and the side rejoins before it. The other knobs make
//! the mistakes that neither may have.
//!
//! hybrid.rs does not take this model's word for it. It has its own launches checked, by the same
//! validator, before it forks (`sparkplug_core::backend::lanes`). `tests/gate.rs` holds the model to the table of that
//! gate, launch by launch.
//!
//! The launches are the device kernels CUDA_KERNELS.md §4.1 counts (a GDP block with a latent MoE
//! is 14, a DSA block 17); L4 fuses the gate with `latent_down` (a two-job launch) and the reduce
//! with `latent_up`, two fewer per block. Costs are the step model's per launch (SPEC §4.1):
//! `bytes ÷ 225 GB/s + 2.5 µs`, with the stored sizes of recipe `w25-int4-mxfp8` (WEIGHT_FORMAT.md)
//! and the expert occupancy model.
use crate::ir::{Node, NodeId, Program, Range, ResId, StreamId, ORIGIN};
use crate::validate::TimeModel;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{smqa_parts_floats, SpkSlotView, SpkStepCtl, SPK_MAX_ENTRIES, SPK_STEP_ROWS};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use std::fmt;
use std::mem::offset_of;

/// Bytes ÷ this, plus [`LAUNCH_US`], is a launch's time alone (the step model).
pub const PRACTICAL_GB_S: f64 = 225.0;
pub const LAUNCH_US: f64 = 2.5;
/// Measured streaming bandwidth (M1): the floor of any overlap.
pub const MEASURED_GB_S: f64 = 233.0;
/// The time model of ADR-013 §3.3. An event edge costs half the M1 eager fork/join pair (5.5 µs) `[MEASURED, eager]`, a
/// lost PDL edge a launch gap `[ESTIMATE]`.
pub const GB10: TimeModel = TimeModel { gb_s: MEASURED_GB_S, edge_us: 2.75, pdl_us: LAUNCH_US };

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Dsa,
}

/// Where the side stream rejoins the origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    BeforeSharedW2,
    AfterSharedW2,
    /// Never: the capture ends with the side stream unjoined.
    Never,
}

/// Who adds the routed experts' output, `lat_up`, to the shared expert's: the side has to have
/// rejoined before that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sum {
    /// `shared_w2`, in its epilogue.
    SharedW2,
    /// The K02 behind the block, from `shared_w2`'s f32 output.
    NextK02,
}

/// The buffer the routed path reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedInput {
    /// `xb`, the shortcut read of the block's first K02 (what hybrid.rs gives the router).
    Shortcut,
    /// `xa`, which the FFN read rewrites while the side stream would still read it.
    FfnRead,
}

/// How a block's routed path is placed on a side stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    pub join: Join,
    pub sum: Sum,
    pub routed_input: RoutedInput,
    /// The side stream waits on an event the origin records after the block's first K02.
    pub fork: bool,
    /// L4 fusion: router + `latent_down` and experts + `latent_up` as one launch each.
    pub l4: bool,
}

impl Split {
    /// What hybrid.rs emits: fork after the first K02, join after `shared_w2`; the next K02 adds.
    pub const DUAL: Split = Split { join: Join::AfterSharedW2, sum: Sum::NextK02, routed_input: RoutedInput::Shortcut, fork: true, l4: false };
    /// The split ADR-013 §3.1 began with: join before `shared_w2`, which adds.
    pub const EPILOGUE: Split = Split { join: Join::BeforeSharedW2, sum: Sum::SharedW2, ..Split::DUAL };
}

/// Bytes each launch streams (stored sizes, recipe `w25-int4-mxfp8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bytes {
    pub gdp_wqkv: u64,
    /// `w_decay_beta` and `conv1d`, read by K09.
    pub gdp_small: u64,
    pub gdp_o: u64,
    pub dsa_qkv: u64,
    /// `indexer.wk_weights_proj`, read by the K11 append.
    pub dsa_wk: u64,
    pub dsa_wq_b: u64,
    pub dsa_o: u64,
    pub gate: u64,
    pub latent_down: u64,
    pub latent_up: u64,
    pub shared_w1: u64,
    pub shared_w2: u64,
    /// One expert's record (W25: 1,769,472 B).
    pub expert_record: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dims {
    /// Rows of the pass, those of every entry together.
    pub rows: u32,
    /// Slots in the step, with a window of as many rows each (`K + 1` in a decode step).
    pub entries: u32,
    pub d_model: u32,
    pub experts: u32,
    pub top_k: u32,
    pub latent: u32,
    pub hidden: u32,
    pub gdp: GdpGeom,
    pub attn_heads: u32,
    pub head_dim: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub idx_topk: u32,
    /// Positions the indexer scans (the design context of SPEC §4.5).
    pub context: u32,
    /// `distinct(rows) = a · (1 − exp(−b · rows / a))`.
    pub occupancy: (f64, f64),
    pub bytes: Bytes,
}

impl Dims {
    pub fn nemochonk_nano(rows: u32) -> Dims {
        Dims {
            rows,
            entries: 1,
            d_model: 3072,
            experts: 512,
            top_k: 10,
            latent: 768,
            hidden: 4096,
            gdp: GdpGeom { heads: 24, key_dim: 128, value_dim: 64, householder: 3 },
            attn_heads: 16,
            head_dim: 256,
            idx_heads: 4,
            idx_dim: 128,
            idx_topk: 2048,
            context: 5633,
            occupancy: (92.0, 8.46),
            bytes: Bytes {
                gdp_wqkv: 32_735_232,
                gdp_small: 589_824 + 135_168,
                gdp_o: 2_727_936,
                dsa_qkv: 14_598_144,
                dsa_wk: 811_008,
                dsa_wq_b: 1_622_016,
                dsa_o: 12_976_128,
                gate: 3_145_728,
                latent_down: 2_433_024,
                latent_up: 2_433_024,
                shared_w1: 7_274_496,
                shared_w2: 7_274_496,
                expert_record: 1_769_472,
            },
        }
    }

    /// Whether a decode step of `mixers` can have these dimensions. Those of a mixer that is not among them may be
    /// zero.
    ///
    /// Entries, windows and rows are bounded as in the engine, experts and routes as in K05. The other bounds lie far
    /// above any model, and below them no size that is computed here overflows.
    pub fn check(&self, mixers: &[Mixer]) -> Result<(), BadDims> {
        let Dims { rows, entries, d_model, experts, top_k, latent, hidden, gdp, attn_heads, head_dim, idx_heads, idx_dim, idx_topk, context, .. } = *self;
        let b = &self.bytes;
        let mixer_bytes = [b.gdp_wqkv, b.gdp_small, b.gdp_o, b.dsa_qkv, b.dsa_wk, b.dsa_wq_b, b.dsa_o];
        let moe_bytes = [b.gate, b.latent_down, b.latent_up, b.shared_w1, b.shared_w2, b.expert_record];
        let most_bytes = mixer_bytes.into_iter().chain(moe_bytes).fold(0, u64::max);
        let (g, a) = (mixers.contains(&Mixer::Gdp) as u32, mixers.contains(&Mixer::Dsa) as u32);
        const WIDTH: u32 = 1 << 15;
        const COUNT: u32 = 1 << 7;
        const POSITIONS: u32 = 1 << 24;
        #[rustfmt::skip]
        let bounds = [
            // What, how many, the fewest and the most.
            ("entries", entries, 1, SPK_MAX_ENTRIES),
            ("rows", rows, 1, SPK_STEP_ROWS),
            ("rows of an entry", rows.div_ceil(entries.max(1)), 1, WindowLimits::MAX_ROWS),
            ("d_model", d_model, 1, WIDTH),
            ("experts", experts, 1, 1024),
            ("top_k", top_k, 1, experts.min(32)),
            ("latent", latent, 1, WIDTH),
            ("hidden", hidden, 1, WIDTH),
            ("gdp.heads", gdp.heads, g, COUNT),
            ("gdp.key_dim", gdp.key_dim, g, WIDTH),
            ("gdp.value_dim", gdp.value_dim, g, WIDTH),
            ("gdp.householder", gdp.householder, g, COUNT),
            ("attn_heads", attn_heads, a, COUNT),
            ("head_dim", head_dim, a, WIDTH),
            ("idx_heads", idx_heads, a, COUNT),
            ("idx_dim", idx_dim, a, WIDTH),
            ("idx_topk", idx_topk, a, POSITIONS),
            ("context", context, a, POSITIONS),
        ]
        .map(|(what, is, least, most)| (what, is as u64, least as u64, most as u64));
        for (what, is, least, most) in bounds.into_iter().chain([("bytes", most_bytes, 0, 1 << 48)]) {
            if !(least..=most).contains(&is) {
                return Err(BadDims::Outside { what, is, least, most });
            }
        }
        if rows % entries != 0 {
            return Err(BadDims::Uneven { rows, entries });
        }
        let (most, per_row) = self.occupancy;
        if !(most > 0.0 && most.is_finite() && per_row > 0.0 && per_row.is_finite()) {
            return Err(BadDims::Occupancy(most, per_row));
        }
        Ok(())
    }

    /// The different experts that the routes of all rows go to: what the occupancy model says, but no more than there
    /// are routes, or experts.
    pub fn distinct_experts(&self) -> f64 {
        let (a, b) = self.occupancy;
        let routes = self.rows as f64 * self.top_k as f64;
        // Rows that hardly share an expert have an `a` far above `b · rows`. The exponential is then 1 but for its last bits, and
        // `exp_m1` has the difference to 1 that a subtraction loses.
        (-a * (-b * self.rows as f64 / a).exp_m1()).min(routes).min(self.experts as f64)
    }

    /// The experts' bytes of one block.
    pub fn expert_bytes(&self) -> u64 {
        (self.distinct_experts() * self.bytes.expert_record as f64).round() as u64
    }

    /// K09's bytes: its small weights, and the recurrent state read once an entry and written per row. At most `u64::MAX`, for
    /// dimensions that [`Dims::check`] has not seen.
    pub fn gdp_scan_bytes(&self) -> u64 {
        // As `GdpGeom::recurrent_bytes`, which would overflow.
        let state = [self.gdp.value_dim, self.gdp.key_dim, 4].into_iter().fold(self.gdp.heads as u64, |n, by| n.saturating_mul(by as u64));
        self.bytes.gdp_small.saturating_add((self.rows as u64 + self.entries as u64).saturating_mul(state))
    }

    /// The positions whose keys K11 scores for an entry, and the positions that K12 attends to for a row. A row that sees no
    /// more than `idx_topk` positions takes them all, and none of them is scored.
    fn positions(&self) -> (u32, u32) {
        if self.context > self.idx_topk {
            (self.context, self.idx_topk)
        } else {
            (0, self.context)
        }
    }
}

/// Why no decode step has the [`Dims`] it was asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BadDims {
    /// `what` is not in `least..=most`.
    Outside { what: &'static str, is: u64, least: u64, most: u64 },
    /// The entries cannot have the same number of rows each.
    Uneven { rows: u32, entries: u32 },
    /// The numbers of the occupancy model are not both above zero and finite, and no number of experts comes out.
    Occupancy(f64, f64),
}

impl fmt::Display for BadDims {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            BadDims::Outside { what, is, least, most } => write!(f, "{what}: {is}, outside {least} to {most}"),
            BadDims::Uneven { rows, entries } => write!(f, "{rows} rows are not the same number for each of {entries} entries"),
            BadDims::Occupancy(most, per_row) => write!(f, "an occupancy of ({most}, {per_row}) gives no number of experts"),
        }
    }
}

impl std::error::Error for BadDims {}

/// Byte ranges of `SpkStepCtl` (512 B, one for each entry) the block's kernels touch.
pub mod ctl {
    use super::*;
    /// What the host writes before a step and every kernel may read: `request_seed` … `pad0`.
    pub const INPUTS: (u64, u64) = (0, offset_of!(SpkStepCtl, n_emit) as u64);
    /// K05 `atomicAdd`s the routes it keeps.
    pub const ACTIVE_ROUTES: (u64, u64) = field(offset_of!(SpkStepCtl, active_routes));
    /// K09, K13 and the L1 screen `atomicOr` a fault bit.
    pub const FLAGS_OUT: (u64, u64) = field(offset_of!(SpkStepCtl, flags_out));
    /// The row that the step before committed (K14): K09 goes back to that row's state.
    pub const COMMIT_ROW: (u64, u64) = field(offset_of!(SpkStepCtl, commit_row));
    const fn field(at: usize) -> (u64, u64) {
        (at as u64, at as u64 + 4)
    }
}

/// The buffers of one program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bufs {
    pub streams: ResId,
    pub xa: ResId,
    pub xb: ResId,
    pub upd: ResId,
    pub gdp_u: ResId,
    pub gdp_o: ResId,
    pub gdp_rec: ResId,
    pub gdp_state: ResId,
    pub qkv: ResId,
    pub x_ln: ResId,
    pub head_w: ResId,
    pub q_idx: ResId,
    pub sel: ResId,
    pub attn: ResId,
    /// Scratch of K11: the indexer's projection in the append, a score for each position in the top-k.
    pub idx_scores: ResId,
    /// Scratch of K12, for the rows that it splits over several blocks.
    pub attn_parts: ResId,
    pub kv: ResId,
    pub index_keys: ResId,
    pub router_logits: ResId,
    pub route_ids: ResId,
    pub route_w: ResId,
    pub groups: ResId,
    pub lat_a: ResId,
    pub moe_h: ResId,
    pub moe_y: ResId,
    pub lat_out: ResId,
    pub lat_up: ResId,
    pub shared_h: ResId,
    pub shared_y: ResId,
    /// What the head reads: the final norm of the last block's streams.
    pub fin: ResId,
    /// The control block of each entry.
    pub ctl: ResId,
    /// The slot record of each entry. The state it points to is `gdp_state`, `kv` and `index_keys`.
    pub slots: ResId,
}

impl Bufs {
    /// The buffers for `d`, which has passed [`Dims::check`].
    fn new(p: &mut Program, d: &Dims) -> Bufs {
        /// Rows of `idx_scores` (hybrid.rs).
        const SCORE_ROWS: u64 = 256;
        let m = d.rows as u64;
        let (dm, k, bf16, f32b) = (d.d_model as u64, d.top_k as u64, 2u64, 4u64);
        let g = d.gdp;
        // Every entry's window behind the positions it has: a row of KV and of index keys for each.
        let (entries, positions) = (d.entries as u64, d.context as u64 + (d.rows / d.entries) as u64);
        let parts = smqa_parts_floats(d.rows.max(WindowLimits::MAX_ROWS), d.idx_topk.div_ceil(32), d.attn_heads, d.head_dim);
        Bufs {
            streams: p.resource("streams", m * 3 * dm * bf16),
            xa: p.resource("xa", m * dm * bf16),
            xb: p.resource("xb", m * dm * bf16),
            upd: p.resource("upd", m * dm * bf16),
            gdp_u: p.resource("gdp_u", m * (g.conv_channels() + g.o_dim()) as u64 * bf16),
            gdp_o: p.resource("gdp_o", m * g.o_dim() as u64 * bf16),
            gdp_rec: p.resource("gdp_rec", m * g.record_bytes()),
            gdp_state: p.resource("gdp state rings", (m + entries) * g.state_bytes()),
            qkv: p.resource("qkv", m * ((d.attn_heads + 2) * d.head_dim) as u64 * bf16),
            x_ln: p.resource("x_ln", m * dm * bf16),
            head_w: p.resource("head_w", m * d.idx_heads as u64 * f32b),
            q_idx: p.resource("q_idx", m * (d.idx_heads * d.idx_dim) as u64 * bf16),
            sel: p.resource("sel", m * d.idx_topk as u64 * 4),
            attn: p.resource("attn", m * (d.attn_heads * d.head_dim) as u64 * bf16),
            idx_scores: p.resource("idx_scores", SCORE_ROWS * positions * f32b),
            attn_parts: p.resource("attn_parts", parts * f32b),
            kv: p.resource("kv rows", entries * positions * kv_row_bytes(d.head_dim) as u64),
            index_keys: p.resource("index keys", entries * positions * index_key_bytes(d.idx_dim) as u64),
            router_logits: p.resource("router_logits", m * d.experts as u64 * f32b),
            route_ids: p.resource("route_ids", m * k * 4),
            route_w: p.resource("route_w", m * k * 4),
            groups: p.resource("groups", GroupsLayout::new(d.experts, d.rows, d.top_k).bytes()),
            lat_a: p.resource("lat_a", m * d.latent as u64 * bf16),
            moe_h: p.resource("moe_h", m * k * d.hidden as u64 * 2),
            moe_y: p.resource("moe_y", m * k * d.latent as u64 * f32b),
            lat_out: p.resource("lat_out", m * d.latent as u64 * bf16),
            lat_up: p.resource("lat_up", m * dm * bf16),
            shared_h: p.resource("shared_h", m * d.hidden as u64 * bf16),
            shared_y: p.resource("shared_y", m * dm * f32b),
            fin: p.resource("fin", m * dm * bf16),
            ctl: p.resource("ctl", entries * SpkStepCtl::BYTES as u64),
            slots: p.resource("slots", entries * SpkSlotView::BYTES as u64),
        }
    }
}

/// One MoE block's launches. Under L4, `latent_down == router` and `latent_up == reduce`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockLaunches {
    pub mixer_read: NodeId,
    pub ffn_read: NodeId,
    /// `k_router_gate`, the routed path's first launch.
    pub router: NodeId,
    /// `k_router_select`, which counts the routes into `ctl.active_routes`.
    pub select: NodeId,
    pub latent_down: NodeId,
    pub expert_w1: NodeId,
    pub expert_w2: NodeId,
    pub reduce: NodeId,
    pub latent_up: NodeId,
    pub shared_w1: NodeId,
    pub shared_w2: NodeId,
}

/// The routed path's launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Routed {
    router: NodeId,
    select: NodeId,
    latent_down: NodeId,
    expert_w1: NodeId,
    expert_w2: NodeId,
    reduce: NodeId,
    latent_up: NodeId,
}

/// A program of consecutive MoE blocks.
#[derive(Debug, Clone)]
pub struct Blocks {
    pub program: Program,
    pub bufs: Bufs,
    pub blocks: Vec<BlockLaunches>,
    /// The side stream, when split.
    pub side: Option<StreamId>,
    /// The K02 behind the last block, in a [`trunk`].
    pub readout: Option<NodeId>,
}

fn timed(n: Node, bytes: u64) -> Node {
    n.cost(bytes, bytes as f64 / (PRACTICAL_GB_S * 1e3) + LAUNCH_US)
}

/// Bytes of the control block, in that of each entry.
fn ctl_ranges(p: &Program, b: &Bufs, (start, end): (u64, u64)) -> Vec<Range> {
    let block = SpkStepCtl::BYTES as u64;
    (0..p.resources[b.ctl].bytes / block).map(|e| p.range(b.ctl, e * block + start, end - start)).collect()
}

fn mixer(p: &mut Program, d: &Dims, b: &Bufs, m: Mixer) {
    // What leads a kernel to the state of an entry.
    let entries = |n: Node| ctl_ranges(p, b, ctl::INPUTS).into_iter().fold(n, Node::reads).reads(p.all(b.slots));
    match m {
        Mixer::Gdp => {
            let scan = entries(Node::new("gdp scan", "K09")).reads(p.all(b.gdp_u)).reads(p.all(b.xa)).updates(p.all(b.gdp_state));
            let scan = ctl_ranges(p, b, ctl::COMMIT_ROW).into_iter().fold(scan, Node::reads);
            let scan = ctl_ranges(p, b, ctl::FLAGS_OUT).into_iter().fold(scan, Node::updates);
            let scan = scan.writes(p.all(b.gdp_o)).writes(p.all(b.gdp_rec));
            p.launch(ORIGIN, timed(Node::new("gdp.wqkv_gate", "K03").reads(p.all(b.xa)).writes(p.all(b.gdp_u)), d.bytes.gdp_wqkv));
            p.launch(ORIGIN, timed(scan, d.gdp_scan_bytes()));
            p.launch(ORIGIN, timed(Node::new("gdp.o_proj", "K03").reads(p.all(b.gdp_o)).writes(p.all(b.upd)), d.bytes.gdp_o));
        }
        Mixer::Dsa => {
            let append = entries(Node::new("dsa append", "K11")).reads(p.all(b.qkv)).reads(p.all(b.xa)).writes(p.all(b.kv)).writes(p.all(b.index_keys));
            let append = append.writes(p.all(b.head_w)).writes(p.all(b.x_ln)).writes(p.all(b.idx_scores));
            let topk = entries(Node::new("dsa top-k", "K11")).reads(p.all(b.q_idx)).reads(p.all(b.head_w)).reads(p.all(b.index_keys));
            let topk = topk.writes(p.all(b.sel)).writes(p.all(b.idx_scores));
            let attend = entries(Node::new("dsa attend", "K12")).reads(p.all(b.qkv)).reads(p.all(b.kv)).reads(p.all(b.sel));
            let attend = attend.writes(p.all(b.attn)).writes(p.all(b.attn_parts));
            p.launch(ORIGIN, timed(Node::new("dsa.qkv_proj", "K03").reads(p.all(b.xa)).writes(p.all(b.qkv)), d.bytes.dsa_qkv));
            p.launch(ORIGIN, timed(append, d.bytes.dsa_wk));
            p.launch(ORIGIN, timed(Node::new("dsa.indexer.wq_b", "K03").reads(p.all(b.x_ln)).writes(p.all(b.q_idx)), d.bytes.dsa_wq_b));
            let (scored, attended) = d.positions();
            // Each entry has keys of its own to scan.
            p.launch(ORIGIN, timed(topk, d.entries as u64 * scored as u64 * index_key_bytes(d.idx_dim) as u64));
            p.launch(ORIGIN, timed(attend, d.rows as u64 * attended as u64 * kv_row_bytes(d.head_dim) as u64));
            p.launch(ORIGIN, timed(Node::new("dsa.o_proj", "K03").reads(p.all(b.attn)).writes(p.all(b.upd)), d.bytes.dsa_o));
        }
    }
}

/// K05 … `latent_up` on stream `s`, reading `x`.
fn routed(p: &mut Program, s: StreamId, d: &Dims, b: &Bufs, x: ResId, l4: bool) -> Routed {
    let gate = Node::new("router gate", "K05").reads(p.all(x)).writes(p.all(b.router_logits));
    let gate = if d.rows > 8 { gate.writes(p.all(b.groups)) } else { gate };
    let down = Node::new("moe.latent_down", "K03").reads(p.all(x)).writes(p.all(b.lat_a));
    let select = ctl_ranges(p, b, ctl::ACTIVE_ROUTES).into_iter().fold(Node::new("router select", "K05"), Node::updates);
    let select = select.reads(p.all(b.router_logits)).writes(p.all(b.route_ids)).writes(p.all(b.route_w)).writes(p.all(b.groups));
    // W1 and W2 each stream half of every record; a window of several rows launches them alone.
    let alone = |n: Node| if d.rows > 1 { n.no_pdl() } else { n };
    let w1 = alone(Node::new("experts W1", "K06").reads(p.all(b.lat_a)).reads(p.all(b.groups)).writes(p.all(b.moe_h)).writes(p.all(b.moe_y)));
    // Which slots have a route is not known here. What W2 leaves of `moe_y`, the marks of W1, the reduction finds.
    let w2 = alone(Node::new("experts W2", "K06").reads(p.all(b.moe_h)).reads(p.all(b.groups)).updates(p.all(b.moe_y)));
    let reduce = Node::new("experts reduce + latent norm", "K06").updates(p.all(b.moe_y)).writes(p.all(b.lat_out));
    let up = Node::new("moe.latent_up", "K03").reads(p.all(b.lat_out)).writes(p.all(b.lat_up));
    let (half, rest) = (d.expert_bytes() / 2, d.expert_bytes() - d.expert_bytes() / 2);
    // One launch for two: what the second reads of the first's is no longer read from before the launch.
    let merge = |name: &str, a: Node, mut b: Node| {
        b.reads.retain(|r| !a.reads.contains(r) && !a.writes.contains(r));
        Node { name: name.into(), family: "L4", reads: [a.reads, b.reads].concat(), writes: [a.writes, b.writes].concat(), ..a }
    };
    let (router, select, latent_down) = if l4 {
        let r = p.launch(s, timed(merge("router gate ‖ latent_down", gate, down), d.bytes.gate + d.bytes.latent_down));
        (r, p.launch(s, timed(select, 0)), r)
    } else {
        let r = p.launch(s, timed(gate, d.bytes.gate));
        let sel = p.launch(s, timed(select, 0));
        (r, sel, p.launch(s, timed(down, d.bytes.latent_down)))
    };
    let expert_w1 = p.launch(s, timed(w1, half));
    let expert_w2 = p.launch(s, timed(w2, rest));
    let (reduce, latent_up) = if l4 {
        let r = p.launch(s, timed(merge("experts reduce + latent_up", reduce, up), d.bytes.latent_up));
        (r, r)
    } else {
        let r = p.launch(s, timed(reduce, 0));
        (r, p.launch(s, timed(up, d.bytes.latent_up)))
    };
    Routed { router, select, latent_down, expert_w1, expert_w2, reduce, latent_up }
}

fn launches(mixer_read: NodeId, ffn_read: NodeId, r: Routed, shared_w1: NodeId, shared_w2: NodeId) -> BlockLaunches {
    let Routed { router, select, latent_down, expert_w1, expert_w2, reduce, latent_up } = r;
    BlockLaunches { mixer_read, ffn_read, router, select, latent_down, expert_w1, expert_w2, reduce, latent_up, shared_w1, shared_w2 }
}

/// `mixers.len()` consecutive MoE blocks: on the origin alone in hybrid.rs's order (`split` none),
/// or with each block's routed path on one side stream. Where the next K02 adds a block's halves ([`Sum::NextK02`]), those
/// of the last block are left as they are: it is a [`trunk`] that has a K02 behind it.
///
/// # Panics
/// With the reason, for dimensions that [`try_blocks`] refuses.
pub fn blocks(d: &Dims, mixers: &[Mixer], split: Option<Split>) -> Blocks {
    try_blocks(d, mixers, split).unwrap_or_else(|why| panic!("no blocks: {why}"))
}

/// [`blocks`], for dimensions that may be wrong.
pub fn try_blocks(d: &Dims, mixers: &[Mixer], split: Option<Split>) -> Result<Blocks, BadDims> {
    d.check(mixers)?;
    Ok(emit(d, mixers, split, false))
}

/// The blocks, and the K02 that reads the streams behind them for the head: what hybrid.rs launches from the embedding to
/// the head, of a trunk in which every block has experts. The first K02 is that of any other block here. In hybrid.rs it has
/// no update to add yet, so it neither reads `upd` nor writes `streams`.
pub fn trunk(d: &Dims, mixers: &[Mixer], split: Option<Split>) -> Result<Blocks, BadDims> {
    d.check(mixers)?;
    Ok(emit(d, mixers, split, true))
}

fn emit(d: &Dims, mixers: &[Mixer], split: Option<Split>, readout: bool) -> Blocks {
    let mut p = Program::new();
    let b = Bufs::new(&mut p, d);
    let side = split.map(|_| p.stream());
    let sum = split.map_or(Sum::SharedW2, |s| s.sum);
    let mut out = vec![];
    // K02: what the sublayer before it computed goes into `streams`, and the inputs of the next are read off them.
    let k02 = |p: &mut Program, name: &str, update: &[ResId], out: &[ResId]| {
        let n = update.iter().fold(Node::new(name, "K02").updates(p.all(b.streams)), |n, &u| n.reads(p.all(u)));
        let n = out.iter().fold(n, |n, &x| n.writes(p.all(x)));
        p.launch(ORIGIN, timed(n, 0))
    };
    let halves = [b.shared_y, b.lat_up];
    // What the block before block `i` left for its K02.
    let before = |i: usize| if i > 0 && sum == Sum::NextK02 { &halves[..] } else { std::slice::from_ref(&b.upd) };
    let shared_w1 = |p: &mut Program| {
        let n = Node::new("moe.shared.w1", "K03").reads(p.all(b.xa)).writes(p.all(b.shared_h));
        p.launch(ORIGIN, timed(n, d.bytes.shared_w1))
    };
    let shared_w2 = |p: &mut Program| {
        let n = match sum {
            Sum::SharedW2 => Node::new("moe.shared.w2 + lat_up", "K03").reads(p.all(b.shared_h)).reads(p.all(b.lat_up)).writes(p.all(b.upd)),
            Sum::NextK02 => Node::new("moe.shared.w2", "K03").reads(p.all(b.shared_h)).writes(p.all(b.shared_y)),
        };
        p.launch(ORIGIN, timed(n, d.bytes.shared_w2))
    };
    for (i, &m) in mixers.iter().enumerate() {
        let mixer_read = k02(&mut p, "mixer read ‖ shortcut read", before(i), &[b.xa, b.xb]);
        let launches = match (split, side) {
            (Some(sp), Some(s)) => {
                if sp.fork {
                    p.edge(ORIGIN, s);
                }
                let x = match sp.routed_input {
                    RoutedInput::Shortcut => b.xb,
                    RoutedInput::FfnRead => b.xa,
                };
                let r = routed(&mut p, s, d, &b, x, sp.l4);
                mixer(&mut p, d, &b, m);
                let ffn_read = k02(&mut p, "ffn read", &[b.upd], &[b.xa]);
                let w1 = shared_w1(&mut p);
                if sp.join == Join::BeforeSharedW2 {
                    p.edge(s, ORIGIN);
                }
                let w2 = shared_w2(&mut p);
                if sp.join == Join::AfterSharedW2 {
                    p.edge(s, ORIGIN);
                }
                launches(mixer_read, ffn_read, r, w1, w2)
            }
            _ => {
                mixer(&mut p, d, &b, m);
                let ffn_read = k02(&mut p, "ffn read", &[b.upd], &[b.xa]);
                let r = routed(&mut p, ORIGIN, d, &b, b.xb, false);
                let w1 = shared_w1(&mut p);
                launches(mixer_read, ffn_read, r, w1, shared_w2(&mut p))
            }
        };
        out.push(launches);
    }
    let readout = readout.then(|| k02(&mut p, "readout", before(mixers.len()), &[b.fin]));
    Blocks { program: p, bufs: b, blocks: out, side, readout }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::{sources, Source};
    use crate::ir::Op;
    use crate::schedule::schedule;
    use crate::validate::{check, estimate, validate, HazardKind, Rejected, Violation, Warning};

    const BOTH: [Mixer; 3] = [Mixer::Gdp, Mixer::Dsa, Mixer::Gdp];

    fn hazard(r: &crate::validate::Report, kind: HazardKind, first: NodeId, second: NodeId) -> Option<Range> {
        r.violations.iter().find_map(|v| match v {
            Violation::Hazard { kind: k, first: f, second: s, at } if *k == kind && *f == first && *s == second => Some(*at),
            _ => None,
        })
    }

    #[test]
    fn the_split_of_hybrid_rs_validates_and_one_stream_needs_no_edges() {
        let d = Dims::nemochonk_nano(3);
        let one = blocks(&d, &BOTH, None);
        let r = validate(&one.program);
        assert!(r.ok() && r.cross_edges == 0 && r.warnings.is_empty(), "{r:?}");
        for (split, l4) in [(Split::DUAL, false), (Split::DUAL, true), (Split::EPILOGUE, false), (Split::EPILOGUE, true)] {
            let two = blocks(&d, &BOTH, Some(Split { l4, ..split }));
            let r = validate(&two.program);
            assert!(r.ok(), "{r:?}\n{}", two.program);
            // A fork and a join per block.
            assert_eq!(r.cross_edges, 2 * BOTH.len());
            let mut after_a_wait = 0;
            for (i, bl) in two.blocks.iter().enumerate() {
                // The router follows the fork; from the second block on it also follows the previous
                // block's last side launch. Whoever adds the two halves follows the join, and the origin's
                // launch before it: `shared_w2`, or the next block's K02.
                let adds = match split.sum {
                    Sum::SharedW2 => Some(bl.shared_w2),
                    Sum::NextK02 => two.blocks.get(i + 1).map(|next| next.mixer_read),
                };
                for (node, mixed) in [(Some(bl.router), i > 0), (adds, true)] {
                    let Some(node) = node else { continue };
                    assert!(r.warnings.contains(&Warning::PdlAfterWait { node }));
                    assert_eq!(r.warnings.contains(&Warning::MixedInEdges { node }), mixed);
                    after_a_wait += 1 + mixed as usize;
                }
            }
            assert_eq!(r.warnings.len(), after_a_wait);
            // L4 takes two launches per block off the side stream, and no bytes.
            assert_eq!(two.program.nodes.len(), one.program.nodes.len() - if l4 { 2 * BOTH.len() } else { 0 });
            let bytes = |b: &Blocks| b.program.nodes.iter().map(|n| n.bytes).sum::<u64>();
            assert_eq!(bytes(&two), bytes(&one));
        }
    }

    #[test]
    fn each_misplaced_edge_is_caught() {
        let d = Dims::nemochonk_nano(3);
        // Joined after shared_w2 when its epilogue adds: it reads lat_up while latent_up writes it.
        let late = blocks(&d, &BOTH, Some(Split { join: Join::AfterSharedW2, ..Split::EPILOGUE }));
        let r = validate(&late.program);
        for bl in &late.blocks {
            let at = hazard(&r, HazardKind::Raw, bl.latent_up, bl.shared_w2).expect("lat_up race");
            assert_eq!(at, late.program.all(late.bufs.lat_up));
        }
        // When the next K02 adds, a join before shared_w2 only comes early.
        assert!(validate(&blocks(&d, &BOTH, Some(Split { join: Join::BeforeSharedW2, ..Split::DUAL })).program).ok());
        for split in [Split::DUAL, Split::EPILOGUE] {
            // The routed path fed from xa: the FFN read rewrites it under the router and latent_down.
            let xa = blocks(&d, &BOTH, Some(Split { routed_input: RoutedInput::FfnRead, ..split }));
            let r = validate(&xa.program);
            for bl in &xa.blocks {
                assert_eq!(hazard(&r, HazardKind::War, bl.router, bl.ffn_read), Some(xa.program.all(xa.bufs.xa)));
                assert!(hazard(&r, HazardKind::War, bl.latent_down, bl.ffn_read).is_some());
            }
            // No fork: the side stream's work is outside the capture, its record binds nothing.
            let unforked = blocks(&d, &BOTH, Some(Split { fork: false, ..split }));
            let r = validate(&unforked.program);
            let s = unforked.side.unwrap();
            assert!(r.violations.iter().any(|v| matches!(v, Violation::Uncaptured { stream, .. } if *stream == s)));
            assert!(r.violations.iter().any(|v| matches!(v, Violation::WaitBeforeRecord { stream: ORIGIN, .. })));
            // No join: unjoined at the end, the next block's K02 rewrites xb under the router, and who adds
            // lat_up reads it while latent_up writes it.
            let open = blocks(&d, &BOTH, Some(Split { join: Join::Never, ..split }));
            let r = validate(&open.program);
            assert!(r.violations.contains(&Violation::Unjoined { stream: open.side.unwrap() }));
            for w in open.blocks.windows(2) {
                assert_eq!(hazard(&r, HazardKind::War, w[0].router, w[1].mixer_read), Some(open.program.all(open.bufs.xb)));
                let adds = if split.sum == Sum::NextK02 { w[1].mixer_read } else { w[0].shared_w2 };
                assert_eq!(hazard(&r, HazardKind::Raw, w[0].latent_up, adds), Some(open.program.all(open.bufs.lat_up)));
            }
        }
    }

    #[test]
    fn the_router_and_the_scan_share_the_control_block_without_a_conflict() {
        // The real offsets: inputs are the first 256 bytes; the two atomics are separate words.
        assert_eq!(ctl::INPUTS, (0, 256));
        assert_eq!(ctl::FLAGS_OUT, (332, 336));
        assert_eq!(ctl::ACTIVE_ROUTES, (376, 380));
        let d = Dims::nemochonk_nano(3);
        let two = blocks(&d, &[Mixer::Gdp], Some(Split::DUAL));
        let (select, scan) = (&two.program.nodes[two.blocks[0].select], &two.program.nodes.iter().find(|n| n.family == "K09").unwrap());
        let words = |n: &Node| n.writes.iter().filter(|r| r.res == two.bufs.ctl).map(|r| (r.start, r.end)).collect::<Vec<_>>();
        assert_eq!(words(select), vec![ctl::ACTIVE_ROUTES]);
        assert_eq!(words(scan), vec![ctl::FLAGS_OUT]);
        // Had K09 written the block as a whole (a struct store), the split would race the router.
        let mut p = two.program.clone();
        let k09 = p.nodes.iter().position(|n| n.family == "K09").unwrap();
        let whole = p.all(two.bufs.ctl);
        p.nodes[k09].writes.push(whole);
        let r = validate(&p);
        assert!(hazard(&r, HazardKind::Waw, two.blocks[0].select, k09).is_some(), "{r:?}");
    }

    #[test]
    fn at_k2_overlap_gains_at_most_what_the_bandwidth_floor_leaves() {
        let d = Dims::nemochonk_nano(3);
        assert!((d.distinct_experts() - 22.18).abs() < 0.01);
        let m = GB10;
        // (mixer, bytes, one stream µs, floor µs) — the 20 GDP and 8 DSA MoE blocks — and the longest path (µs)
        // when shared_w2 adds, then when the next K02 does.
        let pins = [(Mixer::Gdp, 101_141_729u64, 484.519, 434.085, [275.370, 256.979]), (Mixer::Dsa, 95_802_725, 468.290, 411.170, [275.370, 240.751])];
        let mut step_gain = 0.0;
        for (mx, bytes, one_us, floor_us, path_us) in pins {
            let one = blocks(&d, &[mx], None);
            // The device kernels of CUDA_KERNELS.md §4.1: mixer (with its K02) + latent MoE.
            assert_eq!(one.program.nodes.len(), if mx == Mixer::Gdp { 4 + 10 } else { 7 + 10 });
            let e1 = estimate(&one.program, &m);
            let b: u64 = one.program.nodes.iter().map(|n| n.bytes).sum();
            assert_eq!(b, bytes);
            // One stream is the step model: bytes ÷ 225 GB/s + 2.5 µs a launch.
            assert!((e1.serial_us - (b as f64 / 225e3 + one.program.nodes.len() as f64 * LAUNCH_US)).abs() < 1e-6);
            assert!((e1.us - one_us).abs() < 1e-3 && e1.us == e1.serial_us, "{e1:?}");
            for (split, path_us) in [Split::EPILOGUE, Split::DUAL].into_iter().zip(path_us) {
                let two = blocks(&d, &[mx], Some(split));
                let e2 = estimate(&two.program, &m);
                assert_eq!(two.program.nodes.iter().map(|n| n.bytes).sum::<u64>(), bytes);
                // Two streams: the longest path is far below what the bytes need at 233 GB/s.
                assert!((e2.critical_us - path_us).abs() < 1e-3 && (e2.floor_us - floor_us).abs() < 1e-3, "{mx:?} {split:?}: {e2:?}");
                assert_eq!(e2.us, e2.floor_us);
                // What is left to gain: the launch gaps and 225 → 233 GB/s, nothing more. So the longest path
                // that the later join saves is not in it.
                let gain = e1.us - e2.us;
                assert!((gain - (b as f64 * (1.0 / 225e3 - 1.0 / 233e3) + one.program.nodes.len() as f64 * LAUNCH_US)).abs() < 1e-6);
                if split == Split::DUAL {
                    step_gain += gain * if mx == Mixer::Gdp { 20.0 } else { 8.0 };
                }
            }
        }
        // At most 1.47 ms of the 19.31 ms K = 2 design step [ROOFLINE].
        assert!((step_gain / 1e3 - 1.466).abs() < 1e-3, "{step_gain}");
    }

    /// The table at the head of this file, launch by launch in the order of issue: what each reads, then what it writes.
    #[test]
    fn each_launch_touches_what_the_table_says() {
        #[rustfmt::skip]
        let table = [
            ("mixer read ‖ shortcut read", "streams, upd", "streams, xa, xb"),
            ("router gate", "xb", "router_logits"),
            ("router select", "ctl[376..380], router_logits", "ctl[376..380], route_ids, route_w, groups"),
            ("moe.latent_down", "xb", "lat_a"),
            ("experts W1", "lat_a, groups", "moe_h, moe_y"),
            ("experts W2", "moe_h, groups, moe_y", "moe_y"),
            ("experts reduce + latent norm", "moe_y", "moe_y, lat_out"),
            ("moe.latent_up", "lat_out", "lat_up"),
            ("gdp.wqkv_gate", "xa", "gdp_u"),
            ("gdp scan", "ctl[0..256], slots, gdp_u, xa, gdp state rings, ctl[328..332], ctl[332..336]", "gdp state rings, ctl[332..336], gdp_o, gdp_rec"),
            ("gdp.o_proj", "gdp_o", "upd"),
            ("ffn read", "streams, upd", "streams, xa"),
            ("moe.shared.w1", "xa", "shared_h"),
            ("moe.shared.w2", "shared_h", "shared_y"),
            ("mixer read ‖ shortcut read", "streams, shared_y, lat_up", "streams, xa, xb"),
            ("dsa.qkv_proj", "xa", "qkv"),
            ("dsa append", "ctl[0..256], slots, qkv, xa", "kv rows, index keys, head_w, x_ln, idx_scores"),
            ("dsa.indexer.wq_b", "x_ln", "q_idx"),
            ("dsa top-k", "ctl[0..256], slots, q_idx, head_w, index keys", "sel, idx_scores"),
            ("dsa attend", "ctl[0..256], slots, qkv, kv rows, sel", "attn, attn_parts"),
            ("dsa.o_proj", "attn", "upd"),
            ("readout", "streams, shared_y, lat_up", "streams, fin"),
        ]
        .map(|(name, reads, writes)| (name.to_string(), reads.to_string(), writes.to_string()));
        // Launches that are alike are listed once.
        let spelled = |d: &Dims, split: Split| {
            let p = trunk(d, &[Mixer::Gdp, Mixer::Dsa], Some(split)).unwrap().program;
            let name = |r: &Range| if *r == p.all(r.res) { String::new() } else { format!("[{}..{}]", r.start, r.end) };
            let names = |ranges: &[Range]| ranges.iter().map(|r| p.resources[r.res].name.clone() + &name(r)).collect::<Vec<_>>().join(", ");
            let mut all = vec![];
            for n in &p.nodes {
                let row = (n.name.clone(), names(&n.reads), names(&n.writes));
                if !all.contains(&row) {
                    all.push(row);
                }
            }
            all
        };
        let differs = |d: &Dims, split| spelled(d, split).into_iter().filter(|row| !table.contains(row)).collect::<Vec<_>>();
        assert_eq!(spelled(&nano(1, 3), Split::DUAL), table);
        let adds = ("moe.shared.w2 + lat_up", "shared_h, lat_up", "upd");
        let reads = ("readout", "streams, upd", "streams, fin");
        assert_eq!(differs(&nano(1, 3), Split::EPILOGUE), [adds, reads].map(|(n, r, w)| (n.to_string(), r.to_string(), w.to_string())));
        // Under L4 a fused launch reads what either of its two found there before it, once, and nothing that the first of them
        // leaves the second.
        let fused = [("router gate ‖ latent_down", "xb", "router_logits, lat_a"), ("experts reduce + latent_up", "moe_y", "moe_y, lat_out, lat_up")];
        assert_eq!(differs(&nano(1, 3), Split { l4: true, ..Split::DUAL }), fused.map(|(n, r, w)| (n.to_string(), r.to_string(), w.to_string())));
        // From nine rows on the gate of K05 clears the counters that the selection adds to.
        assert_eq!(differs(&nano(1, 8), Split::DUAL), []);
        let gate = differs(&nano(9, 1), Split::DUAL).into_iter().find(|row| row.0 == "router gate");
        assert_eq!(gate.map(|row| row.2), Some("router_logits, groups".to_string()));
        // K06 launches the two stages of a window of several rows alone, everything else as a dependent launch.
        let alone = |d: &Dims| {
            let p = blocks(d, &[Mixer::Gdp, Mixer::Dsa], None).program;
            p.nodes.into_iter().filter(|n| !n.pdl).map(|n| n.name).collect::<Vec<_>>()
        };
        assert_eq!(alone(&nano(1, 1)), Vec::<String>::new());
        assert_eq!(alone(&nano(1, 2)), ["experts W1", "experts W2"].repeat(2));
    }

    /// The splits whose launches do what one stream does, and that one stream.
    fn sound() -> Vec<Option<Split>> {
        let early = Split { join: Join::BeforeSharedW2, ..Split::DUAL };
        let two = [Split::DUAL, Split::EPILOGUE, early].into_iter().flat_map(|s| [Some(s), Some(Split { l4: true, ..s })]);
        [None].into_iter().chain(two).collect()
    }

    /// Entries, and rows of each.
    const STEPS: [(u32, u32); 7] = [(1, 1), (1, 3), (1, 8), (3, 3), (8, 2), (16, 2), (4, 8)];

    fn nano(entries: u32, window: u32) -> Dims {
        Dims { entries, ..Dims::nemochonk_nano(entries * window) }
    }

    /// What the launches of the trunk `b`, issued in the order of `p`, read that is not what they are there to read.
    fn miswired(b: &Blocks, p: &Program) -> Vec<String> {
        let Bufs { streams, xa, upd, gdp_state, kv, index_keys, groups, moe_y, lat_up, shared_y, ctl, slots, .. } = b.bufs;
        let found = sources(p).unwrap();
        let (name, buffer) = (|n: NodeId| &p.nodes[n].name[..], |s: &Source| &p.resources[s.at.res].name[..]);
        let after = |i: usize| b.blocks.get(i + 1).map(|l| l.mixer_read).or(b.readout).unwrap();
        let mut wrong = vec![];
        for (i, l) in b.blocks.iter().enumerate() {
            // A launch reads what its own block has computed. The streams and the state outlive a block, and the first
            // K02 takes what the block before has left.
            let own = l.mixer_read..after(i);
            for n in own.clone().skip(1) {
                let scratch = found[n].iter().filter(|s| ![streams, gdp_state, kv, index_keys, ctl, slots].contains(&s.at.res));
                let others = scratch.filter(|s| !s.writer.is_some_and(|w| own.contains(&w)));
                wrong.extend(others.map(|s| format!("{} reads {} of another block", name(n), buffer(s))));
            }
            let added = found.iter().flatten().filter(|s| s.at.res == lat_up && s.writer == Some(l.latent_up)).count();
            if added != 1 {
                wrong.push(format!("the experts of block {i} are added {added} times"));
            }
        }
        // Where a buffer has several writers, or is read in the next block: the one that it has to be.
        let mut expect = |n: NodeId, res: ResId, writer: Option<NodeId>| {
            let others = found[n].iter().filter(|s| s.at.res == res && s.writer != writer);
            wrong.extend(others.map(|s| format!("{} reads {} of {:?}, not of {:?}", name(n), buffer(s), s.writer.map(name), writer.map(name))));
        };
        let mut last_k02 = None;
        for (i, l) in b.blocks.iter().enumerate() {
            for n in l.mixer_read..after(i) {
                expect(n, xa, Some(if n == l.shared_w1 { l.ffn_read } else { l.mixer_read }));
            }
            expect(l.expert_w1, groups, Some(l.select));
            expect(l.expert_w2, groups, Some(l.select));
            expect(l.expert_w2, moe_y, Some(l.expert_w1));
            expect(l.reduce, moe_y, Some(l.expert_w2));
            // The halves of the block: in the epilogue of `shared_w2`, or in the next K02.
            expect(l.shared_w2, lat_up, Some(l.latent_up));
            expect(after(i), upd, Some(l.shared_w2));
            expect(after(i), lat_up, Some(l.latent_up));
            expect(after(i), shared_y, Some(l.shared_w2));
            expect(l.mixer_read, streams, last_k02);
            expect(l.ffn_read, streams, Some(l.mixer_read));
            last_k02 = Some(l.ffn_read);
        }
        expect(b.readout.unwrap(), streams, last_k02);
        wrong
    }

    /// The experts of a block get its own routes and latents, and what comes of them is added to its own shared expert.
    #[test]
    fn every_block_computes_from_what_it_has_computed() {
        for (entries, window) in STEPS {
            for split in sound() {
                let b = trunk(&nano(entries, window), &BOTH, split).unwrap();
                let r = check(&b.program).unwrap();
                assert_eq!(r.cross_edges, if split.is_some() { 2 * BOTH.len() } else { 0 });
                assert_eq!(miswired(&b, &b.program), Vec::<String>::new(), "{entries} × {window} {split:?}");
                // The K02 behind the last block writes for the head. The blocks before it are those of `blocks`.
                let k02 = b.readout.unwrap();
                assert!(b.program.nodes[k02].writes.contains(&b.program.all(b.bufs.fin)));
                let without = blocks(&nano(entries, window), &BOTH, split);
                assert_eq!((without.readout, &without.program.nodes[..]), (None, &b.program.nodes[..k02]));
            }
        }
    }

    /// On one stream nothing races, so the validator passes any order. Two neighbours that can change places are not
    /// both in the routed path, or both beside it, but for `latent_down`, which has no use for the routes.
    #[test]
    fn a_launch_that_changes_places_on_one_stream_is_told_by_what_it_reads() {
        let b = trunk(&nano(1, 3), &BOTH, None).unwrap();
        let mut harmless = vec![];
        for i in 1..b.program.ops.len() {
            let mut p = b.program.clone();
            p.ops.swap(i - 1, i);
            assert!(check(&p).is_ok());
            if miswired(&b, &p).is_empty() {
                harmless.push([i - 1, i].map(|n| &b.program.nodes[n].name[..]));
            }
        }
        let pairs = [["ffn read", "router gate"], ["router select", "moe.latent_down"], ["moe.latent_up", "moe.shared.w1"]];
        assert_eq!(harmless, pairs.repeat(BOTH.len()));
    }

    /// A block has two edges, so four events. Each is needed, and none can order one launch less.
    #[test]
    fn every_event_is_where_it_has_to_be() {
        for split in [Split::DUAL, Split::EPILOGUE].into_iter().flat_map(|s| [s, Split { l4: true, ..s }]) {
            let whole = trunk(&nano(1, 3), &BOTH, Some(split)).unwrap().program;
            let mut events = 0;
            for (i, &(s, op)) in whole.ops.iter().enumerate() {
                let launch = |&(at, op): &(StreamId, Op)| at == s && matches!(op, Op::Launch(_));
                // A record goes in front of the last launch before it, a wait behind the next one after it.
                let to = match op {
                    Op::Launch(_) => continue,
                    Op::Record(_) => whole.ops[..i].iter().rposition(launch),
                    Op::Wait(_) => whole.ops[i..].iter().position(launch).map(|n| i + n),
                };
                events += 1;
                let mut p = whole.clone();
                p.ops.remove(i);
                assert!(matches!(check(&p), Err(Rejected::Unsafe(_))), "{split:?} without op {i}, {op:?}");
                p.ops.insert(to.expect("a launch to hold back"), (s, op));
                assert!(matches!(check(&p), Err(Rejected::Unsafe(_))), "{split:?} with op {i}, {op:?}, a launch away");
            }
            assert_eq!(events, 4 * BOTH.len());
        }
    }

    #[test]
    fn dimensions_that_no_step_has_are_refused_by_name() {
        type Set = fn(&mut Dims, u32);
        let bounds: [(&str, Set, u32); 17] = [
            ("entries", |d, x| d.entries = x, 16),
            ("rows", |d, x| d.rows = x, 32),
            ("d_model", |d, x| d.d_model = x, 32_768),
            ("experts", |d, x| d.experts = x, 1024),
            ("top_k", |d, x| d.top_k = x, 32),
            ("latent", |d, x| d.latent = x, 32_768),
            ("hidden", |d, x| d.hidden = x, 32_768),
            ("gdp.heads", |d, x| d.gdp.heads = x, 128),
            ("gdp.key_dim", |d, x| d.gdp.key_dim = x, 32_768),
            ("gdp.value_dim", |d, x| d.gdp.value_dim = x, 32_768),
            ("gdp.householder", |d, x| d.gdp.householder = x, 128),
            ("attn_heads", |d, x| d.attn_heads = x, 128),
            ("head_dim", |d, x| d.head_dim = x, 32_768),
            ("idx_heads", |d, x| d.idx_heads = x, 128),
            ("idx_dim", |d, x| d.idx_dim = x, 32_768),
            ("idx_topk", |d, x| d.idx_topk = x, 1 << 24),
            ("context", |d, x| d.context = x, 1 << 24),
        ];
        let base = Dims { entries: 16, ..Dims::nemochonk_nano(32) };
        let outside = |what, is: u32, most: u32| Err(BadDims::Outside { what, is: is as u64, least: 1, most: most as u64 });
        // All of them as large as they may be: in a test an overflow panics.
        let mut largest = base;
        for (what, set, most) in bounds {
            for is in [0, most + 1, u32::MAX] {
                let mut d = base;
                set(&mut d, is);
                assert_eq!(d.check(&BOTH), outside(what, is, most));
                assert_eq!(try_blocks(&d, &BOTH, None).err(), d.check(&BOTH).err());
                assert_eq!(trunk(&d, &BOTH, Some(Split::DUAL)).err(), d.check(&BOTH).err());
            }
            set(&mut largest, most);
            assert_eq!(largest.check(&BOTH), Ok(()), "{what}");
        }
        largest.bytes = Bytes { gdp_small: 1 << 48, gate: 1 << 48, latent_down: 1 << 48, latent_up: 1 << 48, expert_record: 1 << 48, ..largest.bytes };
        largest.occupancy = (f64::MAX, f64::MAX);
        assert_eq!(largest.distinct_experts(), 1024.0);
        for split in sound() {
            let p = trunk(&largest, &BOTH, split).unwrap().program;
            assert!(p.resources.iter().all(|r| r.bytes > 0));
            assert!(estimate(&p, &GB10).us <= schedule(&p, &GB10).unwrap().us);
        }
        let mut d = base;
        d.bytes.latent_up = (1 << 48) + 1;
        assert_eq!(d.check(&BOTH), Err(BadDims::Outside { what: "bytes", is: (1 << 48) + 1, least: 0, most: 1 << 48 }));

        // More routes than experts, a window longer than the engine's, and rows that are no whole windows.
        assert_eq!(Dims { experts: 9, ..base }.check(&BOTH), outside("top_k", 10, 9));
        assert_eq!(Dims::nemochonk_nano(9).check(&BOTH), outside("rows of an entry", 9, 8));
        let uneven = Dims { entries: 3, ..Dims::nemochonk_nano(8) }.check(&BOTH).unwrap_err();
        assert_eq!(uneven, BadDims::Uneven { rows: 8, entries: 3 });
        assert_eq!(uneven.to_string(), "8 rows are not the same number for each of 3 entries");
        assert_eq!(outside("top_k", 0, 32).unwrap_err().to_string(), "top_k: 0, outside 1 to 32");
        for (a, b) in [(0.0, 8.46), (92.0, 0.0), (-92.0, 8.46), (f64::NAN, 8.46), (92.0, f64::NAN), (f64::INFINITY, 8.46), (92.0, f64::INFINITY)] {
            let why = Dims { occupancy: (a, b), ..base }.check(&BOTH).unwrap_err();
            assert!(matches!(why, BadDims::Occupancy(..)));
            assert_eq!(why.to_string(), format!("an occupancy of ({a}, {b}) gives no number of experts"));
        }
    }

    #[test]
    fn a_trunk_does_not_have_the_dimensions_of_a_mixer_that_it_lacks() {
        let d = Dims::nemochonk_nano(3);
        let no_gdp = Dims { gdp: GdpGeom { heads: 0, key_dim: 0, value_dim: 0, householder: 0 }, ..d };
        let no_dsa = Dims { attn_heads: 0, head_dim: 0, idx_heads: 0, idx_dim: 0, idx_topk: 0, context: 0, ..d };
        for (lacks, has, not) in [(no_gdp, Mixer::Dsa, Mixer::Gdp), (no_dsa, Mixer::Gdp, Mixer::Dsa)] {
            let b = trunk(&lacks, &[has; 2], Some(Split::DUAL)).unwrap();
            assert!(check(&b.program).is_ok());
            assert_eq!(b.program.nodes, trunk(&d, &[has; 2], Some(Split::DUAL)).unwrap().program.nodes);
            assert!(matches!(lacks.check(&[has, not]), Err(BadDims::Outside { is: 0, .. })));
        }
        // Without a block there is only the K02 in front of the head.
        let none = trunk(&d, &[], Some(Split::DUAL)).unwrap();
        assert!(check(&none.program).is_ok_and(|r| r.launches == 1) && none.readout == Some(0));
    }

    #[test]
    #[should_panic(expected = "no blocks: rows: 0, outside 1 to 32")]
    fn blocks_of_no_rows_panic_with_the_reason() {
        blocks(&Dims::nemochonk_nano(0), &BOTH, None);
    }

    #[test]
    fn the_routes_and_the_experts_bound_how_many_experts_are_read() {
        // The occupancy model on its own passes 8 experts, and 2 routes.
        assert_eq!(Dims { experts: 8, top_k: 8, ..Dims::nemochonk_nano(3) }.distinct_experts(), 8.0);
        assert_eq!(Dims { top_k: 2, ..Dims::nemochonk_nano(1) }.distinct_experts(), 2.0);
        let mut last = 0.0;
        for rows in 1..=32 {
            let d = Dims::nemochonk_nano(rows);
            let distinct = d.distinct_experts();
            assert!(distinct > last && distinct <= (10 * rows).min(512) as f64, "{rows}: {distinct}");
            assert_eq!(d.expert_bytes(), (distinct * 1_769_472.0).round() as u64);
            last = distinct;
        }
    }

    /// Each row has 8.46 experts of its own when there is no end to how many there can be. An `a` of 1e17 gave three rows 22 of
    /// them, and one from 1e18 on none.
    #[test]
    fn rows_that_share_no_expert_bring_their_own() {
        for a in [1e3, 1e6, 1e12, 1e15, 1e16, 1e17, 1e18, 1e100, f64::MAX] {
            let d = Dims { occupancy: (a, 8.46), ..Dims::nemochonk_nano(3) };
            assert_eq!(d.check(&BOTH), Ok(()));
            let (distinct, own) = (d.distinct_experts(), 3.0 * 8.46);
            // The next term of the exponential.
            assert!(distinct <= own + 1e-12 && own - distinct <= own * own / a + 1e-12, "{a}: {distinct}");
            assert!(d.expert_bytes().abs_diff((distinct * 1_769_472.0) as u64) <= 1);
        }
    }

    /// The bytes of dimensions that [`Dims::check`] refuses can be asked for all the same.
    #[test]
    fn bytes_that_are_more_than_a_number_holds_are_its_largest() {
        let d = Dims::nemochonk_nano(3);
        assert_eq!(d.gdp_scan_bytes(), d.bytes.gdp_small + 4 * d.gdp.recurrent_bytes());
        let most = u32::MAX;
        let gdp = GdpGeom { heads: most, key_dim: most, value_dim: most, householder: most };
        let bytes = Bytes { gdp_small: u64::MAX, expert_record: u64::MAX, ..d.bytes };
        let largest = Dims { rows: most, entries: most, top_k: most, experts: most, gdp, bytes, ..d };
        assert!(largest.check(&BOTH).is_err());
        assert_eq!((largest.gdp_scan_bytes(), largest.expert_bytes()), (u64::MAX, u64::MAX));
        assert_eq!(Dims { gdp, ..d }.gdp_scan_bytes(), u64::MAX);
        let none = Dims { rows: 0, entries: 0, ..d };
        assert_eq!((none.gdp_scan_bytes(), none.expert_bytes()), (d.bytes.gdp_small, 0));
    }

    /// A row that sees no more positions than the indexer picks takes them all (K11, `k_dsa_select`). There are no keys to score
    /// then, and K12 leaves out what is not there. It was said to read 2,048 rows of KV of a context of one.
    #[test]
    fn a_context_no_longer_than_the_selection_is_attended_to_whole() {
        for (context, scored, attended) in [(1, 0, 1), (300, 0, 300), (2047, 0, 2047), (2048, 0, 2048), (2049, 2049, 2048), (5633, 5633, 2048)] {
            let b = blocks(&Dims { context, ..nano(2, 3) }, &[Mixer::Dsa], None);
            let launch = |name: &str| b.program.nodes.iter().find(|n| n.name == name).unwrap();
            assert_eq!(launch("dsa top-k").bytes, 2 * scored * 132, "{context} positions");
            assert_eq!(launch("dsa attend").bytes, 6 * attended * 528, "{context} positions");
            // No row is said to read more of its entry's than there is.
            assert!(launch("dsa attend").bytes <= 3 * b.program.resources[b.bufs.kv].bytes);
        }
    }

    /// What more entries cost: K09 reads a state for each, and K11 scans the keys of each.
    #[test]
    fn a_batch_reads_the_state_of_every_entry() {
        let bytes = |d: &Dims, family: &str| {
            let b = blocks(d, &[Mixer::Gdp, Mixer::Dsa], None);
            b.program.nodes.iter().filter(|n| n.family == family).map(|n| n.bytes).sum::<u64>()
        };
        let (one, batch) = (nano(1, 8), nano(4, 2));
        assert_eq!(bytes(&batch, "K09") - bytes(&one, "K09"), 3 * 786_432);
        assert_eq!(bytes(&batch, "K11") - bytes(&one, "K11"), 3 * 5633 * 132);
        for family in ["K03", "K05", "K06", "K12"] {
            assert_eq!(bytes(&batch, family), bytes(&one, family));
        }
        let buffers = |d: &Dims| {
            let b = blocks(d, &BOTH, None);
            [b.bufs.gdp_state, b.bufs.kv, b.bufs.index_keys, b.bufs.ctl, b.bufs.slots].map(|r| b.program.resources[r].bytes)
        };
        // A ring holds the state before the window and one behind each of its rows.
        assert_eq!(buffers(&one), [9 * 887_808, 5641 * 528, 5641 * 132, 512, SpkSlotView::BYTES as u64]);
        assert_eq!(buffers(&batch), [4 * 3 * 887_808, 4 * 5635 * 528, 4 * 5635 * 132, 4 * 512, 4 * SpkSlotView::BYTES as u64]);
        // K12 can split the rows of the longest window, however few there are.
        let parts = |entries, window| {
            let b = blocks(&nano(entries, window), &BOTH, None);
            b.program.resources[b.bufs.attn_parts].bytes
        };
        assert_eq!([parts(1, 1), parts(4, 2), parts(2, 8)], [parts(1, 8), parts(1, 8), 2 * parts(1, 8)]);
    }

    /// Two splits of the same bytes: the bounds of [`estimate`] are the same for both, the schedules are not.
    #[test]
    fn a_later_join_leaves_the_mixer_nothing_to_wait_for() {
        let d = Dims::nemochonk_nano(3);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
        // For each mixer, in µs: the time when `shared_w2` adds and how long the origin waits in it, then the time when
        // the next K02 adds. In both the origin has some time alone.
        let pins = [(Mixer::Gdp, (449.084, 15.891, 42.581), (439.637, 29.440)), (Mixer::Dsa, (429.429, 32.120, 42.581), (415.193, 13.211))];
        for (mx, early, late) in pins {
            let one = blocks(&d, &[mx], None).program;
            let s = schedule(&one, &GB10).unwrap();
            let serial = estimate(&one, &GB10).serial_us;
            assert!(near(s.us, serial) && near(s.lanes[ORIGIN].alone_us, serial));
            let [epilogue, dual] = [Split::EPILOGUE, Split::DUAL].map(|split| {
                let p = blocks(&d, &[mx], Some(split)).program;
                let (s, e) = (schedule(&p, &GB10).unwrap(), estimate(&p, &GB10));
                assert!(e.us == e.floor_us && s.us > e.us && s.us < serial, "{mx:?} {split:?}: {s:?}");
                s
            });
            let origin = |s: &crate::Schedule| (s.us, s.lanes[ORIGIN].wait_us, s.lanes[ORIGIN].alone_us);
            let (us, wait, alone) = origin(&epilogue);
            assert!(near(us, early.0) && near(wait, early.1) && near(alone, early.2), "{epilogue:?}");
            let (us, wait, alone) = origin(&dual);
            assert!(near(us, late.0) && wait == 0.0 && near(alone, late.1), "{dual:?}");
            // The side waits for the K02 in front of the fork, and is never alone.
            assert!(near(dual.lanes[1].wait_us, LAUNCH_US + GB10.edge_us) && dual.lanes[1].alone_us == 0.0);
        }
        // Eight entries of two rows: the experts of sixteen rows keep the side busy long after the mixer is done, and the origin
        // waits for them at the join (the 294 µs of schedule.rs).
        let batch = schedule(&blocks(&nano(8, 2), &[Mixer::Gdp], Some(Split::DUAL)).program, &GB10).unwrap();
        assert!(near(batch.lanes[ORIGIN].wait_us, 294.103) && near(batch.us, 894.336), "{batch:?}");
        // The 28 blocks of a step.
        let mixers: Vec<Mixer> = (0..28).map(|i| if i % 7 < 5 { Mixer::Gdp } else { Mixer::Dsa }).collect();
        let us = [Split::EPILOGUE, Split::DUAL].map(|split| schedule(&blocks(&d, &mixers, Some(split)).program, &GB10).unwrap().us);
        assert!(near(us[0], 12_417.103) && near(us[1], 12_181.790), "{us:?}");
    }
}

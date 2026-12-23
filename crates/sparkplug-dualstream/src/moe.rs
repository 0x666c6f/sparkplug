//! The trunk's MoE blocks as a step program: the launches `HybridArch::trunk` and `HybridArch::moe`
//! emit (crates/sparkplug-models/src/hybrid.rs), the scratch buffers of `HybridArch::scratch_plan`
//! sized for `rows`, and the `SpkStepCtl` fields each kernel touches (the CUDA sources):
//!
//! | launch | reads | writes |
//! |---|---|---|
//! | K02, mixer read ‖ shortcut read | `streams`, `upd` | `streams`, `xa`, `xb` |
//! | GDP: K03 `wqkv_gate`, K09, K03 `o_proj` | `xa`, state; ctl inputs | `gdp_u`, `gdp_o`, state, `upd`; `ctl.flags_out` (K09 `atomicOr` on a fault) |
//! | DSA: K03 `qkv`, K11 append, K03 `wq_b`, K11 top-k, K12, K03 `o_proj` | `xa`, KV, index keys; ctl inputs | `qkv` … `attn`, KV, `upd` |
//! | K02, FFN read | `streams`, `upd` | `streams`, `xa` |
//! | K05 `k_router_gate` | `xb` | `router_logits` |
//! | K05 `k_router_select` | `router_logits`; ctl inputs | `route_ids`, `route_w`, `groups`; `ctl.active_routes` (`atomicAdd`) |
//! | K03 `latent_down` | `xb` | `lat_a` |
//! | K06 W1, K06 W2 (without PDL for more than one row: `spk_launch_alone`) | `lat_a`, `groups` → `moe_h` | `moe_h`, `moe_y` |
//! | K06 `k_expert_reduce` (slot sum, latent norm) | `moe_y`, `groups` | `lat_out` |
//! | K03 `latent_up` | `lat_out` | `lat_up` |
//! | K03 `shared_w1` | `xa` | `shared_h` |
//! | K03 `shared_w2`, epilogue `+ lat_up` | `shared_h`, `lat_up` | `upd` |
//! | the same in a dual-stream step: no sum, f32 | `shared_h` | `shared_y` |
//! | K02 behind such a block | `streams`, `shared_y`, `lat_up` | `streams`, `xa`, `xb` |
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
//! validator, before it forks (`sparkplug_core::backend::lanes`).
//!
//! The launches are the device kernels CUDA_KERNELS.md §4.1 counts (a GDP block with a latent MoE
//! is 14, a DSA block 17); L4 fuses the gate with `latent_down` (a two-job launch) and the reduce
//! with `latent_up`, two fewer per block. Costs are the step model's per launch (SPEC §4.1):
//! `bytes ÷ 225 GB/s + 2.5 µs`, with the stored sizes of recipe `w25-int4-mxfp8` (WEIGHT_FORMAT.md)
//! and the expert occupancy model.
use crate::ir::{Node, NodeId, Program, Range, ResId, StreamId, ORIGIN};
use sparkplug_core::backend::SpkStepCtl;
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use std::mem::offset_of;

/// Bytes ÷ this, plus [`LAUNCH_US`], is a launch's time alone (the step model).
pub const PRACTICAL_GB_S: f64 = 225.0;
pub const LAUNCH_US: f64 = 2.5;
/// Measured streaming bandwidth (M1): the floor of any overlap.
pub const MEASURED_GB_S: f64 = 233.0;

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
    /// Rows of the pass (`K + 1` in a decode step).
    pub rows: u32,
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

    pub fn distinct_experts(&self) -> f64 {
        let (a, b) = self.occupancy;
        a * (1.0 - (-b * self.rows as f64 / a).exp())
    }

    /// The experts' bytes of one block.
    pub fn expert_bytes(&self) -> u64 {
        (self.distinct_experts() * self.bytes.expert_record as f64).round() as u64
    }

    /// K09's bytes: its small weights, and the recurrent state read once and written per row.
    pub fn gdp_scan_bytes(&self) -> u64 {
        self.bytes.gdp_small + (self.rows as u64 + 1) * self.gdp.recurrent_bytes()
    }
}

/// Byte ranges of `SpkStepCtl` (512 B) the block's kernels touch.
pub mod ctl {
    use super::*;
    /// What the host writes before a step and every kernel may read: `request_seed` … `pad0`.
    pub const INPUTS: (u64, u64) = (0, offset_of!(SpkStepCtl, n_emit) as u64);
    /// K05 `atomicAdd`s the routes it keeps.
    pub const ACTIVE_ROUTES: (u64, u64) = field(offset_of!(SpkStepCtl, active_routes));
    /// K09, K13 and the L1 screen `atomicOr` a fault bit.
    pub const FLAGS_OUT: (u64, u64) = field(offset_of!(SpkStepCtl, flags_out));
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
    pub ctl: ResId,
}

impl Bufs {
    fn new(p: &mut Program, d: &Dims) -> Bufs {
        let m = d.rows.max(1) as u64;
        let (dm, k, bf16, f32b) = (d.d_model as u64, d.top_k as u64, 2u64, 4u64);
        let g = d.gdp;
        Bufs {
            streams: p.resource("streams", m * 3 * dm * bf16),
            xa: p.resource("xa", m * dm * bf16),
            xb: p.resource("xb", m * dm * bf16),
            upd: p.resource("upd", m * dm * bf16),
            gdp_u: p.resource("gdp_u", m * (g.conv_channels() + g.o_dim()) as u64 * bf16),
            gdp_o: p.resource("gdp_o", m * g.o_dim() as u64 * bf16),
            gdp_rec: p.resource("gdp_rec", m * g.record_bytes()),
            gdp_state: p.resource("gdp state ring", (m + 1) * g.state_bytes()),
            qkv: p.resource("qkv", m * ((d.attn_heads + 2) * d.head_dim) as u64 * bf16),
            x_ln: p.resource("x_ln", m * dm * bf16),
            head_w: p.resource("head_w", m * d.idx_heads as u64 * f32b),
            q_idx: p.resource("q_idx", m * (d.idx_heads * d.idx_dim) as u64 * bf16),
            sel: p.resource("sel", m * d.idx_topk as u64 * 4),
            attn: p.resource("attn", m * (d.attn_heads * d.head_dim) as u64 * bf16),
            kv: p.resource("kv rows", (d.context as u64 + m) * kv_row_bytes(d.head_dim) as u64),
            index_keys: p.resource("index keys", (d.context as u64 + m) * index_key_bytes(d.idx_dim) as u64),
            router_logits: p.resource("router_logits", m * d.experts as u64 * f32b),
            route_ids: p.resource("route_ids", m * k * 4),
            route_w: p.resource("route_w", m * k * 4),
            groups: p.resource("groups", GroupsLayout::new(d.experts, m as u32, d.top_k).bytes()),
            lat_a: p.resource("lat_a", m * d.latent as u64 * bf16),
            moe_h: p.resource("moe_h", m * k * d.hidden as u64 * 2),
            moe_y: p.resource("moe_y", m * k * d.latent as u64 * f32b),
            lat_out: p.resource("lat_out", m * d.latent as u64 * bf16),
            lat_up: p.resource("lat_up", m * dm * bf16),
            shared_h: p.resource("shared_h", m * d.hidden as u64 * bf16),
            shared_y: p.resource("shared_y", m * dm * f32b),
            ctl: p.resource("ctl", SpkStepCtl::BYTES as u64),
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
}

fn timed(n: Node, bytes: u64) -> Node {
    n.cost(bytes, bytes as f64 / (PRACTICAL_GB_S * 1e3) + LAUNCH_US)
}

fn ctl_range(p: &Program, b: &Bufs, (start, end): (u64, u64)) -> Range {
    p.range(b.ctl, start, end - start)
}

fn mixer(p: &mut Program, d: &Dims, b: &Bufs, m: Mixer) {
    let inputs = ctl_range(p, b, ctl::INPUTS);
    match m {
        Mixer::Gdp => {
            p.launch(ORIGIN, timed(Node::new("gdp.wqkv_gate", "K03").reads(p.all(b.xa)).writes(p.all(b.gdp_u)), d.bytes.gdp_wqkv));
            let scan = Node::new("gdp scan", "K09").reads(p.all(b.gdp_u)).reads(p.all(b.xa)).reads(inputs).updates(p.all(b.gdp_state));
            let scan = scan.writes(p.all(b.gdp_o)).writes(p.all(b.gdp_rec)).updates(ctl_range(p, b, ctl::FLAGS_OUT));
            p.launch(ORIGIN, timed(scan, d.gdp_scan_bytes()));
            p.launch(ORIGIN, timed(Node::new("gdp.o_proj", "K03").reads(p.all(b.gdp_o)).writes(p.all(b.upd)), d.bytes.gdp_o));
        }
        Mixer::Dsa => {
            let rows = d.rows as u64;
            p.launch(ORIGIN, timed(Node::new("dsa.qkv_proj", "K03").reads(p.all(b.xa)).writes(p.all(b.qkv)), d.bytes.dsa_qkv));
            let append = Node::new("dsa append", "K11").reads(p.all(b.qkv)).reads(p.all(b.xa)).reads(inputs).writes(p.all(b.kv)).writes(p.all(b.index_keys));
            p.launch(ORIGIN, timed(append.writes(p.all(b.head_w)).writes(p.all(b.x_ln)), d.bytes.dsa_wk));
            p.launch(ORIGIN, timed(Node::new("dsa.indexer.wq_b", "K03").reads(p.all(b.x_ln)).writes(p.all(b.q_idx)), d.bytes.dsa_wq_b));
            let topk = Node::new("dsa top-k", "K11").reads(p.all(b.q_idx)).reads(p.all(b.head_w)).reads(p.all(b.index_keys)).reads(inputs).writes(p.all(b.sel));
            p.launch(ORIGIN, timed(topk, d.context as u64 * index_key_bytes(d.idx_dim) as u64));
            let attend = Node::new("dsa attend", "K12").reads(p.all(b.qkv)).reads(p.all(b.kv)).reads(p.all(b.sel)).reads(inputs).writes(p.all(b.attn));
            p.launch(ORIGIN, timed(attend, rows * d.idx_topk as u64 * kv_row_bytes(d.head_dim) as u64));
            p.launch(ORIGIN, timed(Node::new("dsa.o_proj", "K03").reads(p.all(b.attn)).writes(p.all(b.upd)), d.bytes.dsa_o));
        }
    }
}

/// K05 … `latent_up` on stream `s`, reading `x`.
fn routed(p: &mut Program, s: StreamId, d: &Dims, b: &Bufs, x: ResId, l4: bool) -> Routed {
    let gate = Node::new("router gate", "K05").reads(p.all(x)).writes(p.all(b.router_logits));
    let down = Node::new("moe.latent_down", "K03").reads(p.all(x)).writes(p.all(b.lat_a));
    let select =
        Node::new("router select", "K05").reads(p.all(b.router_logits)).reads(ctl_range(p, b, ctl::INPUTS)).updates(ctl_range(p, b, ctl::ACTIVE_ROUTES));
    let select = select.writes(p.all(b.route_ids)).writes(p.all(b.route_w)).writes(p.all(b.groups));
    // W1 and W2 each stream half of every record; a window of several rows launches them alone.
    let alone = |n: Node| if d.rows > 1 { n.no_pdl() } else { n };
    let w1 = alone(Node::new("experts W1", "K06").reads(p.all(b.lat_a)).reads(p.all(b.groups)).writes(p.all(b.moe_h)));
    let w2 = alone(Node::new("experts W2", "K06").reads(p.all(b.moe_h)).reads(p.all(b.groups)).writes(p.all(b.moe_y)));
    let reduce = Node::new("experts reduce + latent norm", "K06").reads(p.all(b.moe_y)).reads(p.all(b.groups)).writes(p.all(b.lat_out));
    let up = Node::new("moe.latent_up", "K03").reads(p.all(b.lat_out)).writes(p.all(b.lat_up));
    let (half, rest) = (d.expert_bytes() / 2, d.expert_bytes() - d.expert_bytes() / 2);
    let merge =
        |name: &str, a: Node, b: Node| Node { name: name.into(), family: "L4", reads: [a.reads, b.reads].concat(), writes: [a.writes, b.writes].concat(), ..a };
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
/// or with each block's routed path on one side stream.
pub fn blocks(d: &Dims, mixers: &[Mixer], split: Option<Split>) -> Blocks {
    let mut p = Program::new();
    let b = Bufs::new(&mut p, d);
    let side = split.map(|_| p.stream());
    let sum = split.map_or(Sum::SharedW2, |s| s.sum);
    let mut out = vec![];
    // K02: what the sublayer before it computed goes into `streams`, and `xa` (and `xb`) are read off them.
    let k02 = |p: &mut Program, name: &str, update: &[ResId], shortcut: bool| {
        let n = Node::new(name, "K02").updates(p.all(b.streams)).writes(p.all(b.xa));
        let n = update.iter().fold(n, |n, u| n.reads(p.all(*u)));
        p.launch(ORIGIN, timed(if shortcut { n.writes(p.all(b.xb)) } else { n }, 0))
    };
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
        let halves = [b.shared_y, b.lat_up];
        let before: &[ResId] = if i > 0 && sum == Sum::NextK02 { &halves } else { &[b.upd] };
        let mixer_read = k02(&mut p, "mixer read ‖ shortcut read", before, true);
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
                let ffn_read = k02(&mut p, "ffn read", &[b.upd], false);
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
                let ffn_read = k02(&mut p, "ffn read", &[b.upd], false);
                let r = routed(&mut p, ORIGIN, d, &b, b.xb, false);
                let w1 = shared_w1(&mut p);
                launches(mixer_read, ffn_read, r, w1, shared_w2(&mut p))
            }
        };
        out.push(launches);
    }
    Blocks { program: p, bufs: b, blocks: out, side }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::{estimate, validate, HazardKind, TimeModel, Violation, Warning};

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
            // L4 takes two launches per block off the side stream.
            assert_eq!(two.program.nodes.len(), one.program.nodes.len() - if l4 { 2 * BOTH.len() } else { 0 });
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
        // Event edges at half the M1 eager fork/join pair (5.5 µs) [MEASURED, eager]; a PDL edge lost
        // costs a launch gap [ESTIMATE].
        let m = TimeModel { gb_s: MEASURED_GB_S, edge_us: 2.75, pdl_us: LAUNCH_US };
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
}

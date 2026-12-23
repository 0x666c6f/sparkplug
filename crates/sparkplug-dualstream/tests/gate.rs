//! The block model (`moe.rs`) against the gate that hybrid.rs asks before it forks
//! (`sparkplug_core::backend::lanes::touches`). Both say what a launch reads and writes: the model of a block that is
//! drawn up from [`Dims`], the gate of the calls that a program makes. Here a block's calls are made at the
//! addresses of the model's buffers, and the two have to agree byte for byte.
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::*;
use sparkplug_dualstream::ir::{NodeId, ResId, StreamId};
use sparkplug_dualstream::lanes::{MEMORY, STATE};
use sparkplug_dualstream::moe::{self, ctl, Blocks, Bufs, Dims, Join, Mixer, RoutedInput, Split, Sum};
use sparkplug_dualstream::{check, touches, validate, Fork, HazardKind, Node, Op, Range, Refused, Rejected, ORIGIN};

/// The weights, which the model leaves out.
const WEIGHTS: Dev = 1 << 60;

/// The address of a buffer, with room for the largest.
fn at(r: ResId) -> Dev {
    (1 + r as u64) << 40
}

fn matrix(n: u32, k: u32) -> SpkWeight {
    SpkWeight { dev: WEIGHTS, bytes: 2 * n as u64 * k as u64, n, k, ..Default::default() }
}

/// The calls of one block, each with the nodes that the model has for it.
struct Calls {
    dims: Dims,
    model: Blocks,
    /// `mixer_read`, before the fork.
    before: (OwnedCall, Vec<NodeId>),
    side: Vec<(OwnedCall, Vec<NodeId>)>,
    origin: Vec<(OwnedCall, Vec<NodeId>)>,
    /// The K02 behind the block.
    after: (OwnedCall, Vec<NodeId>),
}

/// The first block of a trunk of two like it, as `BoundHybrid::trunk` launches it (hybrid.rs).
fn calls(dims: Dims, mixer: Mixer, split: Split) -> Calls {
    let d = dims;
    let model = moe::trunk(&d, &[mixer; 2], Some(split)).unwrap();
    let (b, l, p) = (model.bufs, model.blocks[0], &model.program);
    let bytes = |r: ResId| p.resources[r].bytes;
    let (rows, entry_rows) = (d.rows, if d.entries > 1 { d.rows / d.entries } else { 0 });
    let g = d.gdp;

    let linear =
        |(n, k): (u32, u32), x: ResId, y: ResId, epilogue: u32| SpkLinearArgs { w: matrix(n, k), x: at(x), y: at(y), epilogue, rows, ..Default::default() };
    let k03 = |shape, x, y, epilogue| OwnedCall::LinearDecode(linear(shape, x, y, epilogue));
    let resid = SpkResidNormArgs {
        streams: at(b.streams),
        update: at(b.upd),
        out_a: at(b.xa),
        weight_a: WEIGHTS,
        ops: SPK_RN_WRITE | SPK_RN_READ_A,
        rows,
        d_model: d.d_model,
        ..Default::default()
    };
    let both = SpkResidNormArgs { ops: SPK_RN_WRITE | SPK_RN_READ_A | SPK_RN_READ_B, weight_b: WEIGHTS, out_b: at(b.xb), ..resid };
    let halves = SpkResidNormArgs { ops: both.ops | SPK_RN_SUM, plain_in: at(b.shared_y), update: at(b.lat_up), ..both };

    let router = SpkRouterArgs {
        gate: matrix(d.experts, d.d_model),
        bias: WEIGHTS,
        x: at(if split.routed_input == RoutedInput::Shortcut { b.xb } else { b.xa }),
        logits: at(b.router_logits),
        ids: at(b.route_ids),
        weights: at(b.route_w),
        groups: at(b.groups),
        ctl: at(b.ctl),
        top_k: d.top_k,
        rows,
        entry_rows,
        ..Default::default()
    };
    let stride_bytes = 256;
    let experts = SpkExpertArgs {
        experts: SpkWeight { bytes: d.experts as u64 * stride_bytes, stride_bytes, ..matrix(d.hidden, d.latent) },
        a: at(b.lat_a),
        groups: at(b.groups),
        h: at(b.moe_h),
        y: at(b.moe_y),
        out: at(b.lat_out),
        latent_norm_weight: WEIGHTS,
        rows,
        chunk_rows: rows,
        top_k: d.top_k,
        ..Default::default()
    };
    let side = vec![
        (OwnedCall::RouterTopk(router), vec![l.router, l.select]),
        (OwnedCall::LinearDecode(SpkLinearArgs { x: router.x, ..linear((d.latent, d.d_model), b.xb, b.lat_a, SPK_EPI_WHT64_HALF) }), vec![l.latent_down]),
        (OwnedCall::W25Decode(experts), vec![l.expert_w1, l.expert_w2, l.reduce]),
        (k03((d.d_model, d.latent), b.lat_out, b.lat_up, SPK_EPI_NONE), vec![l.latent_up]),
    ];

    let mixer_calls = match mixer {
        Mixer::Gdp => {
            let scan = SpkGdpDecodeArgs {
                u: at(b.gdp_u),
                x: at(b.xa),
                out: at(b.gdp_o),
                decay_beta: WEIGHTS,
                conv: WEIGHTS,
                decay_params: WEIGHTS,
                o_norm_weight: WEIGHTS,
                ctl: at(b.ctl),
                slot: at(b.slots),
                rows,
                heads: g.heads,
                key_dim: g.key_dim,
                value_dim: g.value_dim,
                householder: g.householder,
                flags: SPK_GDP_FACTOR_COMMIT,
                d_model: d.d_model,
                records: at(b.gdp_rec),
                entry_rows,
                ..Default::default()
            };
            vec![
                k03((g.conv_channels() + g.o_dim(), d.d_model), b.xa, b.gdp_u, SPK_EPI_NONE),
                OwnedCall::GdpDecode(scan),
                k03((d.d_model, g.o_dim()), b.gdp_o, b.upd, SPK_EPI_NONE),
            ]
        }
        Mixer::Dsa => {
            let scores_rows = 256;
            let index = |ops| SpkDsaIndexArgs {
                qkv: at(b.qkv),
                x: at(b.xa),
                q_idx: at(b.q_idx),
                wk_wp: matrix(d.idx_dim + d.idx_heads, d.d_model),
                q_norm: WEIGHTS,
                k_norm: WEIGHTS,
                head_w: at(b.head_w),
                x_ln: at(b.x_ln),
                sel: at(b.sel),
                ctl: at(b.ctl),
                slot: at(b.slots),
                ops,
                rows,
                topk: d.idx_topk,
                q_heads: d.attn_heads,
                head_dim: d.head_dim,
                idx_heads: d.idx_heads,
                idx_dim: d.idx_dim,
                scores: at(b.idx_scores),
                scores_stride: (bytes(b.idx_scores) / (scores_rows as u64 * 4)) as u32,
                scores_rows,
                entry_rows,
                ..Default::default()
            };
            let attend = SpkSmqaArgs {
                qkv: at(b.qkv),
                sel: at(b.sel),
                out: at(b.attn),
                ctl: at(b.ctl),
                slot: at(b.slots),
                rows,
                heads: d.attn_heads,
                head_dim: d.head_dim,
                topk: d.idx_topk,
                parts: at(b.attn_parts),
                parts_floats: (bytes(b.attn_parts) / 4) as u32,
                entry_rows,
                ..Default::default()
            };
            vec![
                k03(((d.attn_heads + 2) * d.head_dim, d.d_model), b.xa, b.qkv, SPK_EPI_NONE),
                OwnedCall::DsaIndex(index(SPK_DSA_APPEND)),
                k03((d.idx_heads * d.idx_dim, d.d_model), b.x_ln, b.q_idx, SPK_EPI_NONE),
                OwnedCall::DsaIndex(index(SPK_DSA_TOPK)),
                OwnedCall::SmqaAttend(attend),
                k03((d.d_model, d.attn_heads * d.head_dim), b.attn, b.upd, SPK_EPI_NONE),
            ]
        }
    };
    let shared_w2 = match split.sum {
        Sum::NextK02 => k03((d.d_model, d.hidden), b.shared_h, b.shared_y, SPK_EPI_F32),
        Sum::SharedW2 => OwnedCall::LinearDecode(SpkLinearArgs { add: at(b.lat_up), ..linear((d.d_model, d.hidden), b.shared_h, b.upd, SPK_EPI_ADD_BF16) }),
    };
    // The origin's launches between the two K02 of a block are its mixer's.
    let mixer_nodes = (l.mixer_read + 1..l.ffn_read).filter(|n| p.launches().any(|x| x == (ORIGIN, *n)));
    let mut origin: Vec<(OwnedCall, Vec<NodeId>)> = mixer_calls.into_iter().zip(mixer_nodes.map(|n| vec![n])).collect();
    origin.extend([
        (OwnedCall::ResidNorm(resid), vec![l.ffn_read]),
        (k03((d.hidden, d.d_model), b.xa, b.shared_h, SPK_EPI_CLAMPED_RELU2_BF16), vec![l.shared_w1]),
        (shared_w2, vec![l.shared_w2]),
    ]);
    let after = OwnedCall::ResidNorm(if split.sum == Sum::NextK02 { halves } else { both });
    let next = model.blocks[1].mixer_read;
    Calls { dims, before: (OwnedCall::ResidNorm(both), vec![l.mixer_read]), side, origin, after: (after, vec![next]), model }
}

impl Calls {
    fn all(&self) -> impl Iterator<Item = &(OwnedCall, Vec<NodeId>)> {
        [&self.before].into_iter().chain(&self.side).chain(&self.origin).chain([&self.after])
    }
    fn fork(&self) -> Fork {
        let lane = |calls: &[(OwnedCall, Vec<NodeId>)]| calls.iter().map(|(c, _)| *c).collect();
        Fork { side: lane(&self.side), origin: lane(&self.origin) }
    }
}

/// The bytes of `ranges`, in order, with no two that touch.
fn union(mut ranges: Vec<Range>) -> Vec<Range> {
    ranges.sort_by_key(|r| (r.res, r.start));
    let mut out: Vec<Range> = vec![];
    for r in ranges {
        match out.last_mut() {
            Some(last) if last.res == r.res && r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// `from` without the bytes of `gone`.
fn without(from: Vec<Range>, gone: &[Range]) -> Vec<Range> {
    gone.iter().fold(from, |left, g| {
        let cut = |r: Range| if r.overlaps(g) { vec![Range { end: g.start.max(r.start), ..r }, Range { start: g.end.min(r.end), ..r }] } else { vec![r] };
        left.into_iter().flat_map(cut).filter(|r| r.start < r.end).collect()
    })
}

/// What a call reads that it has not written itself, and what it writes. State is one thing to the gate, wherever it
/// lies; weights are left out.
#[derive(Debug, PartialEq)]
struct Bytes {
    reads: Vec<Range>,
    writes: Vec<Range>,
}

fn of_gate(call: &OwnedCall) -> Bytes {
    let n = touches(&call.as_call()).unwrap_or_else(|| panic!("the gate does not know {}", call.family()));
    let kept = |ranges: Vec<Range>| union(ranges.into_iter().filter(|r| r.res == STATE || r.start < WEIGHTS).collect());
    Bytes { reads: kept(n.reads), writes: kept(n.writes) }
}

fn of_model(model: &Blocks, nodes: &[NodeId]) -> Bytes {
    let Bufs { gdp_state, kv, index_keys, .. } = model.bufs;
    let place = |r: &Range| {
        if [gdp_state, kv, index_keys].contains(&r.res) {
            Range { res: STATE, start: 0, end: Dev::MAX }
        } else {
            Range { res: MEMORY, start: at(r.res) + r.start, end: at(r.res) + r.end }
        }
    };
    let (mut reads, mut writes) = (vec![], vec![]);
    for n in nodes.iter().map(|&n| &model.program.nodes[n]) {
        reads.extend(without(n.reads.iter().map(place).collect(), &writes));
        writes.extend(n.writes.iter().map(place));
    }
    Bytes { reads: union(reads), writes: union(writes) }
}

/// Every step the engine has a program for: up to 16 entries, with up to 32 rows in windows of up to 8.
fn shapes() -> impl Iterator<Item = (u32, u32)> {
    let fits = |&(entries, window): &(u32, u32)| entries * window <= SPK_STEP_ROWS;
    (1..=SPK_MAX_ENTRIES).flat_map(|e| (1..=WindowLimits::MAX_ROWS).map(move |w| (e, w))).filter(fits)
}

fn nano(entries: u32, window: u32) -> Dims {
    Dims { entries, ..Dims::nemochonk_nano(entries * window) }
}

#[test]
fn the_model_and_the_gate_name_the_same_bytes() {
    let mut compared = 0;
    for (entries, window) in shapes() {
        for (mixer, split) in [(Mixer::Gdp, Split::DUAL), (Mixer::Dsa, Split::DUAL), (Mixer::Gdp, Split::EPILOGUE), (Mixer::Dsa, Split::EPILOGUE)] {
            let c = calls(nano(entries, window), mixer, split);
            for (call, nodes) in c.all() {
                let (gate, model) = (of_gate(call), of_model(&c.model, nodes));
                let what = || format!("{} of {entries} entries of {window} rows, {mixer:?} {split:?}: {nodes:?}", call.family());
                assert_eq!(model.writes, gate.writes, "{}", what());
                assert_eq!(without(model.reads.clone(), &gate.reads), [], "{}", what());
                // The gate is the wider one in two places. It lets K09, K11 and K12 read every word of a control block that
                // K05 does not count in, and says of whoever writes state that it reads it.
                let wider = |r: &Range| match r.res {
                    STATE => gate.writes.contains(r),
                    _ => (at(c.model.bufs.ctl)..at(c.model.bufs.ctl + 1)).contains(&r.start),
                };
                let unread = without(gate.reads.clone(), &model.reads);
                assert_eq!(unread.into_iter().filter(|r| !wider(r)).collect::<Vec<_>>(), [], "{}", what());
                compared += 1;
            }
            // No launch of the block is without a call.
            let mut nodes: Vec<NodeId> = c.all().flat_map(|(_, n)| n.clone()).collect();
            nodes.sort_unstable();
            nodes.dedup();
            assert_eq!(nodes.len(), 1 + c.model.program.nodes.len() / 2);
        }
    }
    // Two K02, four calls of the side, and six or nine of the origin.
    assert_eq!((shapes().count(), compared), (69, 69 * 2 * (12 + 15)));
}

#[test]
fn the_model_and_the_gate_agree_on_what_may_be_forked() {
    let families = |p: &[Node], found: Vec<(HazardKind, NodeId, NodeId)>| {
        let mut found: Vec<_> = found.into_iter().map(|(kind, a, b)| (format!("{kind:?}"), p[a].family, p[b].family)).collect();
        found.sort_unstable();
        found.dedup();
        found
    };
    let fed_from_xa = |split| Split { routed_input: RoutedInput::FfnRead, ..split };
    // A fork is joined behind both lanes, so an epilogue that adds is a race in it.
    let late = Split { join: Join::AfterSharedW2, ..Split::EPILOGUE };
    for (entries, window) in shapes() {
        for mixer in [Mixer::Gdp, Mixer::Dsa] {
            let sound = calls(nano(entries, window), mixer, Split::DUAL);
            assert_eq!(sound.fork().check(), Ok(()));
            assert!(check(&sound.model.program).is_ok());
            for (split, race) in [
                (fed_from_xa(Split::DUAL), vec![("War", "K03", "K02"), ("War", "K05", "K02")]),
                (late, vec![("Raw", "K03", "K03")]),
                (fed_from_xa(late), vec![("Raw", "K03", "K03"), ("War", "K03", "K02"), ("War", "K05", "K02")]),
            ] {
                let race: Vec<_> = race.into_iter().map(|(kind, a, b)| (kind.to_string(), a, b)).collect();
                let c = calls(nano(entries, window), mixer, split);
                assert!(matches!(check(&c.model.program), Err(Rejected::Unsafe(_))));
                assert!(matches!(c.fork().check(), Err(Refused::Unsafe(_))));
                let lowered = c.fork().lower().unwrap();
                assert_eq!(families(&c.model.program.nodes, validate(&c.model.program).hazards()), race);
                assert_eq!(families(&lowered.nodes, validate(&lowered).hazards()), race);
            }
        }
    }
}

/// The program that the gate makes of a fork is one that this crate has something to say about.
#[test]
fn a_fork_that_the_gate_lets_through_can_be_scheduled() {
    let c = calls(nano(8, 2), Mixer::Dsa, Split::DUAL);
    let p = c.fork().lower().unwrap();
    assert!(check(&p).is_ok_and(|r| r.cross_edges == 2 && r.launches == c.side.len() + c.origin.len()));
    // It has no costs of its own.
    let s = sparkplug_dualstream::schedule(&p, &moe::GB10).unwrap();
    assert_eq!(s.us, 2.0 * moe::GB10.edge_us + moe::GB10.pdl_us);
    // The side's K06 finds what the router and `latent_down` left, and nothing of the origin's.
    let of: Vec<Option<NodeId>> = sparkplug_dualstream::sources(&p).unwrap()[2].iter().map(|s| s.writer).collect();
    assert_eq!(of, [None, Some(1), Some(0), None], "experts, latent, groups, latent norm");
}

/// A control block for each entry, and in it the words that K05 and K09 share it by.
#[test]
fn every_entry_has_control_words_of_its_own() {
    for (entries, window) in shapes() {
        let c = calls(nano(entries, window), Mixer::Gdp, Split::DUAL);
        let p = &c.model.program;
        let scan = p.nodes.iter().position(|n| n.family == "K09").unwrap();
        let select = c.model.blocks[0].select;
        let of_ctl = |ranges: &[Range]| ranges.iter().filter(|r| r.res == c.model.bufs.ctl).map(|r| (r.start, r.end)).collect::<Vec<_>>();
        let of_each = |(start, end): (u64, u64)| (0..entries as u64).map(move |e| (e * 512 + start, e * 512 + end)).collect::<Vec<_>>();
        assert_eq!(of_ctl(&p.nodes[select].writes), of_each(ctl::ACTIVE_ROUTES));
        assert_eq!(of_ctl(&p.nodes[scan].writes), of_each(ctl::FLAGS_OUT));
        // Were the scan to count in the block of one entry what K05 counts there, the lanes would race.
        for word in of_each(ctl::ACTIVE_ROUTES) {
            let mut raced = p.clone();
            raced.nodes[scan].reads.push(Range { res: c.model.bufs.ctl, start: word.0, end: word.1 });
            let found = validate(&raced).hazards();
            assert!(found.contains(&(HazardKind::Raw, select, scan)), "entry at {word:?}: {found:?}");
        }
        assert_eq!(c.dims.entries, entries);
        // The scan and the count are on different lanes, or there would be nothing to race.
        let lane = |node: NodeId| -> StreamId { p.ops.iter().find(|(_, op)| *op == Op::Launch(node)).unwrap().0 };
        assert_eq!((Some(lane(select)), lane(scan)), (c.model.side, ORIGIN));
    }
}

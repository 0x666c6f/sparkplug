//! The gate on hand-made regions. `sparkplug-models` runs it on the forks of the real program, and
//! holds [`touches`] to the reference kernels.
use super::validate::HazardKind;
use super::*;
use crate::reference::ReferenceBackend;
use crate::testing::{InterposedBackend, LaneEvent, LaneLog};

const G: GdpGeom = GdpGeom { heads: 2, key_dim: 8, value_dim: 4, householder: 2 };
const D: u32 = 64;
const EXPERTS: u32 = 8;
const TOP_K: u32 = 2;
const LATENT: u32 = 32;
const HIDDEN: u32 = 128;

/// What the side of a block's fork uses, and what its origin does.
const SIDE: [&str; 10] = ["xb", "router_logits", "route_ids", "route_w", "groups", "lat_a", "moe_h", "moe_y", "lat_out", "lat_up"];
const ORIGINS: [&str; 8] = ["xa", "gdp_u", "gdp_o", "gdp_rec", "upd", "streams", "shared_h", "shared_y"];
const SHARED: [&str; 3] = ["weights", "ctl", "slot"];

/// An address for each name, with a mebibyte for what is there.
fn apart(name: &str) -> Dev {
    let i = SIDE.iter().chain(&ORIGINS).chain(&SHARED).position(|n| *n == name).unwrap_or_else(|| panic!("no {name}"));
    (1 + i as u64) << 20
}

fn matrix(n: u32, k: u32) -> SpkWeight {
    SpkWeight { dev: apart("weights"), bytes: 2 * n as u64 * k as u64, n, k, ..Default::default() }
}

fn linear(rows: u32, (n, k): (u32, u32), x: Dev, y: Dev, epilogue: u32) -> OwnedCall {
    OwnedCall::LinearDecode(SpkLinearArgs { w: matrix(n, k), x, y, epilogue, rows, ..Default::default() })
}

fn experts(rows: u32, at: &dyn Fn(&str) -> Dev) -> SpkExpertArgs {
    SpkExpertArgs {
        experts: SpkWeight { bytes: EXPERTS as u64 * 256, stride_bytes: 256, ..matrix(HIDDEN, LATENT) },
        a: at("lat_a"),
        groups: at("groups"),
        h: at("moe_h"),
        y: at("moe_y"),
        out: at("lat_out"),
        latent_norm_weight: at("weights"),
        rows,
        top_k: TOP_K,
        ..Default::default()
    }
}

/// The fork of a block with experts behind a GDP mixer, as `sparkplug-models` emits it, for `entries` slots of
/// `window` rows, with the buffers at `at`.
fn block(entries: u32, window: u32, at: &dyn Fn(&str) -> Dev) -> Fork {
    let rows = entries * window;
    let entry_rows = if entries > 1 { window } else { 0 };
    let router = SpkRouterArgs {
        gate: matrix(EXPERTS, D),
        bias: at("weights"),
        x: at("xb"),
        logits: at("router_logits"),
        ids: at("route_ids"),
        weights: at("route_w"),
        groups: at("groups"),
        ctl: at("ctl"),
        top_k: TOP_K,
        rows,
        entry_rows,
        ..Default::default()
    };
    let scan = SpkGdpDecodeArgs {
        u: at("gdp_u"),
        x: at("xa"),
        out: at("gdp_o"),
        ctl: at("ctl"),
        slot: at("slot"),
        rows,
        heads: G.heads,
        key_dim: G.key_dim,
        value_dim: G.value_dim,
        householder: G.householder,
        flags: SPK_GDP_FACTOR_COMMIT,
        d_model: D,
        records: at("gdp_rec"),
        entry_rows,
        ..Default::default()
    };
    let ffn_read = SpkResidNormArgs {
        streams: at("streams"),
        update: at("upd"),
        out_a: at("xa"),
        weight_a: at("weights"),
        ops: SPK_RN_WRITE | SPK_RN_READ_A,
        rows,
        d_model: D,
        ..Default::default()
    };
    Fork {
        side: vec![
            OwnedCall::RouterTopk(router),
            linear(rows, (LATENT, D), at("xb"), at("lat_a"), SPK_EPI_WHT64_HALF),
            OwnedCall::W25Decode(experts(rows, at)),
            linear(rows, (D, LATENT), at("lat_out"), at("lat_up"), SPK_EPI_NONE),
        ],
        origin: vec![
            linear(rows, (G.conv_channels() + G.o_dim(), D), at("xa"), at("gdp_u"), SPK_EPI_NONE),
            OwnedCall::GdpDecode(scan),
            linear(rows, (D, G.o_dim()), at("gdp_o"), at("upd"), SPK_EPI_NONE),
            OwnedCall::ResidNorm(ffn_read),
            linear(rows, (HIDDEN, D), at("xa"), at("shared_h"), SPK_EPI_CLAMPED_RELU2_BF16),
            linear(rows, (D, HIDDEN), at("shared_h"), at("shared_y"), SPK_EPI_F32),
        ],
    }
}

/// The kinds of hazard in `fork`, and the families they are between.
fn hazards(fork: &Fork) -> Vec<(HazardKind, &'static str, &'static str)> {
    let p = fork.lower().unwrap();
    validate(&p).hazards().into_iter().map(|(kind, a, b)| (kind, p.nodes[a].family, p.nodes[b].family)).collect()
}

#[test]
fn the_lanes_of_a_block_may_run_at_the_same_time() {
    for (entries, window) in [(1, 1), (1, 3), (3, 1), (2, 3), (16, 2)] {
        assert_eq!(block(entries, window, &apart).check(), Ok(()), "{entries} entries of {window}");
    }
    // The side is let in by the origin and waited for by it, and starts with nothing before it.
    let p = block(1, 3, &apart).lower().unwrap();
    let ops: Vec<String> = p.to_string().lines().map(|l| l.split_whitespace().take(3).collect::<Vec<_>>().join(" ")).collect();
    assert_eq!(ops[..4], ["s0 record e0", "s1 wait e0", "s1 K05 the", "s1 K03 the"]);
    assert_eq!(ops[4..12], ["s1 K06 the", "s1 K03 the", "s0 K03 the", "s0 K09 the", "s0 K03 the", "s0 K02 the", "s0 K03 the", "s0 K03 the"]);
    assert_eq!(ops[12..], ["s1 record e1", "s0 wait e1"]);
    let r = validate(&p);
    assert!(r.ok() && r.cross_edges == 2 && r.launches == 10, "{r:?}");
}

/// The gate goes by addresses: whatever a buffer is called, two at one place are a race.
#[test]
fn two_buffers_at_one_address_are_refused() {
    for s in SIDE {
        for o in ORIGINS {
            let fork = block(1, 3, &|name| apart(if name == o { s } else { name }));
            assert!(matches!(fork.check(), Err(Refused::Unsafe(_))), "`{s}` of the side and `{o}` of the origin");
        }
    }
    // The mistakes of ADR-013 §3.2 that a region can make: the routed experts fed from the buffer that the FFN
    // read writes again, and `lat_up` read before the side is joined.
    let fed_from_xa = block(1, 3, &|name| apart(if name == "xb" { "xa" } else { name }));
    assert_eq!(hazards(&fed_from_xa), [(HazardKind::War, "K05", "K02"), (HazardKind::War, "K03", "K02")]);
    let mut early = block(1, 3, &apart);
    let OwnedCall::LinearDecode(w2) = early.origin.last_mut().unwrap() else { panic!("K03 is the last") };
    (w2.epilogue, w2.add) = (SPK_EPI_ADD_BF16, apart("lat_up"));
    assert_eq!(hazards(&early), [(HazardKind::Raw, "K03", "K03")]);
    let why = early.check().unwrap_err().to_string();
    let (from, to) = (apart("lat_up"), apart("lat_up") + 3 * D as u64 * 2);
    assert_eq!(why, format!("the origin's K03 reads memory [{from:#x}, {to:#x}), which the side's K03 writes, and nothing orders the two"));
}

#[test]
fn one_shared_byte_is_a_race_and_a_shared_edge_is_none() {
    // `lat_up` right in front of `upd`, then a byte into it.
    let bytes = 3 * D as u64 * 2;
    let with = |lat_up: Dev| block(1, 3, &|name| if name == "lat_up" { lat_up } else { apart(name) });
    assert_eq!(with(apart("upd") - bytes).check(), Ok(()));
    let p = with(apart("upd") - bytes + 1).lower().unwrap();
    let found = validate(&p).violations;
    assert!(!found.is_empty());
    for v in &found {
        assert!(v.explain(&p).contains(&format!("[{:#x}, {:#x})", apart("upd"), apart("upd") + 1)), "{}", v.explain(&p));
    }
}

/// K05 counts the routes of each entry in the entry's control block while K09 reads the rest of it.
#[test]
fn the_route_count_is_the_one_word_of_a_control_block_that_k09_leaves_alone() {
    let fork = block(2, 3, &apart);
    let word = |b: u64, offset: usize| {
        let start = apart("ctl") + b * SpkStepCtl::BYTES as u64 + offset as u64;
        Range { res: MEMORY, start, end: start + 4 }
    };
    let (count, flags) = (offset_of!(SpkStepCtl, active_routes), offset_of!(SpkStepCtl, flags_out));
    let (k05, k09) = (touches(&fork.side[0].as_call()).unwrap(), touches(&fork.origin[1].as_call()).unwrap());
    let blocks = Range { res: MEMORY, start: apart("ctl"), end: apart("ctl") + 2 * SpkStepCtl::BYTES as u64 };
    let of_ctl = |ranges: &[Range]| ranges.iter().filter(|r| r.overlaps(&blocks)).copied().collect::<Vec<_>>();
    for b in 0..2 {
        assert_eq!((of_ctl(&k05.reads)[b as usize], of_ctl(&k05.writes)[b as usize]), (word(b, count), word(b, count)));
        assert!(k09.reads.iter().chain(&k09.writes).all(|r| !r.overlaps(&word(b, count))));
        assert_eq!(of_ctl(&k09.writes)[b as usize], word(b, flags));
        // Every other word it may read.
        for offset in (0..SpkStepCtl::BYTES).step_by(4).filter(|o| *o != count) {
            assert!(k09.reads.iter().any(|r| r.overlaps(&word(b, offset))), "entry {b}, byte {offset}");
        }
    }
    assert_eq!((of_ctl(&k05.writes).len(), of_ctl(&k09.writes).len()), (2, 2));
}

/// The slot records' state cannot be told apart: a launch that writes some of it may not run beside one that
/// uses any.
#[test]
fn a_lane_that_writes_state_runs_beside_none_that_uses_it() {
    let index = |ops: u32, out: &str| {
        let wk_wp = matrix(24, D);
        OwnedCall::DsaIndex(SpkDsaIndexArgs { wk_wp, sel: apart(out), slot: apart("slot"), ops, rows: 1, topk: 4, ..Default::default() })
    };
    let attend = |out: &str| OwnedCall::SmqaAttend(SpkSmqaArgs { out: apart(out), slot: apart("slot"), rows: 1, heads: 2, head_dim: 16, ..Default::default() });
    let fork = |side: OwnedCall, origin: OwnedCall| Fork { side: vec![side], origin: vec![origin] };
    let refused = |f: Fork| f.check().map_err(|e| e.to_string());
    assert_eq!(refused(fork(attend("lat_a"), attend("upd"))), Ok(()));
    assert_eq!(refused(fork(index(SPK_DSA_TOPK, "lat_a"), attend("upd"))), Ok(()));
    let why = refused(fork(index(SPK_DSA_APPEND, "lat_a"), attend("upd"))).unwrap_err();
    assert!(why.contains("the origin's K12 reads state") && why.contains("the side's K11 writes"), "{why}");
    let scan = block(1, 1, &apart).origin[1];
    assert!(refused(fork(attend("lat_a"), scan)).is_err());
}

#[test]
fn a_call_the_table_does_not_know_is_refused() {
    let linear = SpkLinearArgs { w: matrix(D, D), x: apart("xa"), y: apart("upd"), rows: 1, ..Default::default() };
    let norm = SpkResidNormArgs { plain_in: apart("xa"), out_a: apart("upd"), ops: SPK_RN_PLAIN, rows: 1, d_model: D, ..Default::default() };
    let router = SpkRouterArgs { gate: matrix(EXPERTS, D), rows: 1, top_k: TOP_K, ..Default::default() };
    let (gdp, dsa, smqa) = (SpkGdpDecodeArgs::default(), SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..Default::default() }, SpkSmqaArgs::default());
    let unknown = [
        // The families of the heads, whose launchers have one scratch for both lanes, of K01 and of prefill.
        OwnedCall::HeadScreen(SpkHeadArgs::default()),
        OwnedCall::SampleVerify(SpkSampleArgs::default()),
        OwnedCall::EmbedGather(SpkEmbedGatherArgs::default()),
        OwnedCall::LinearPrefill(linear),
        OwnedCall::W25Prefill(experts(1, &apart)),
        OwnedCall::GdpPrefill(SpkGdpPrefillArgs::default()),
        // Options: the tap of the 3-tap drafter and its fusion, SwiGLU, an epilogue, an operation and a flag yet to come.
        OwnedCall::ResidNorm(SpkResidNormArgs { ops: SPK_RN_TAP, ..norm }),
        OwnedCall::ResidNorm(SpkResidNormArgs { ops: SPK_RN_PLAIN | SPK_RN_WRITE, ..norm }),
        OwnedCall::ResidNorm(SpkResidNormArgs { ops: SPK_RN_READ_A | 1 << 20, ..norm }),
        OwnedCall::LinearDecode(SpkLinearArgs { epilogue: SPK_EPI_ADD_ROUNDED_BF16, ..linear }),
        OwnedCall::LinearDecode(SpkLinearArgs { epilogue: SPK_EPI_SWIGLU_BF16, ..linear }),
        OwnedCall::LinearDecode(SpkLinearArgs { epilogue: 99, ..linear }),
        OwnedCall::W25Decode(SpkExpertArgs { flags: 2, ..experts(1, &apart) }),
        OwnedCall::GdpDecode(SpkGdpDecodeArgs { flags: 2, rows: 1, ..gdp }),
        OwnedCall::DsaIndex(SpkDsaIndexArgs { ops: SPK_DSA_TOPK | 8, rows: 1, ..dsa }),
        // Rows that the control block picks.
        OwnedCall::LinearDecode(SpkLinearArgs { row_sel: SPK_ROWS_COMMIT, ..linear }),
        OwnedCall::RouterTopk(SpkRouterArgs { row_sel: SPK_ROWS_COMMIT, ..router }),
        OwnedCall::DsaIndex(SpkDsaIndexArgs { row_sel: SPK_ROWS_COMMIT, rows: 1, ..dsa }),
        OwnedCall::SmqaAttend(SpkSmqaArgs { row_sel: SPK_ROWS_COMMIT, rows: 1, ..smqa }),
        // Rows that are not whole entries, an `h` with room for some of the rows, experts without a record.
        OwnedCall::GdpDecode(SpkGdpDecodeArgs { rows: 3, entry_rows: 2, ..gdp }),
        OwnedCall::Mxfp4Moe(SpkExpertArgs { chunk_rows: 1, ..experts(2, &apart) }),
        OwnedCall::Mxfp4Moe(SpkExpertArgs { experts: SpkWeight { stride_bytes: 0, ..matrix(HIDDEN, LATENT) }, ..experts(1, &apart) }),
    ];
    for call in unknown {
        let family = call.family();
        for fork in [Fork { side: vec![call], origin: vec![] }, Fork { side: vec![], origin: vec![call] }] {
            assert_eq!(fork.check(), Err(Refused::Unknown(family)), "{call:?}");
        }
    }
}

/// S2 planes are read where [`SpkWeight::aux`] says, which for W25 experts is no address.
#[test]
fn the_scales_of_mxfp4_experts_are_read_from_their_planes() {
    let planes = SpkWeight { aux: apart("upd"), sub_offsets: [0, 64, 96, 0], ..experts(1, &apart).experts };
    let args = SpkExpertArgs { experts: planes, ..experts(1, &apart) };
    let upd = Range { res: MEMORY, start: apart("upd"), end: apart("upd") + EXPERTS as u64 * 32 };
    let reads = |c: OwnedCall| touches(&c.as_call()).unwrap().reads.contains(&upd);
    assert!(reads(OwnedCall::Mxfp4Moe(args)) && !reads(OwnedCall::W25Decode(args)));
    // Nor is it one for experts whose W2 is stored by column: such a call reads what one by row does.
    let of = |aux| touches(&OwnedCall::Mxfp4Moe(SpkExpertArgs { experts: SpkWeight { aux, ..planes }, ..args }).as_call()).unwrap().reads;
    assert!([SPK_AUX_W2_COLUMNS, SPK_AUX_W2_CROWDED].into_iter().all(|aux| of(aux) == of(0)));
}

fn emit(calls: &[OwnedCall], sink: &mut dyn Backend) -> Result<(), BackendError> {
    calls.iter().try_for_each(|c| sink.launch(&c.as_call()))
}

#[test]
fn a_lane_only_launches() {
    let caps = ReferenceBackend::new().caps().clone();
    let fork = block(1, 2, &apart);
    let taken = Fork::record(&caps, |s| emit(&fork.side, s), |s| emit(&fork.origin, s)).unwrap();
    assert_eq!(format!("{taken:?}"), format!("{fork:?}"), "what the lanes launch, in their order");

    let at = BufSlice { dev: apart("xa"), bytes: 8 };
    let region = HostRegion { addr: at.dev, bytes: 8 };
    type Ask<'a> = &'a dyn Fn(&mut dyn Backend) -> Result<(), BackendError>;
    let others: [(&str, Ask); 11] = [
        ("allocation", &|s| s.alloc(8, MemClass::Scratch).map(drop)),
        ("adoption", &|s| s.adopt(region, true).map(drop)),
        ("copy", &|s| s.copy(at, at)),
        ("write", &|s| s.write(at.dev, &[0])),
        ("read", &|s| s.read(at.dev, &mut [0])),
        ("wait", &|s| s.sync()),
        ("capture", &|s| s.begin_graph()),
        ("graph", &|s| s.run_graph(GraphId(0))),
        ("fork", &|s| s.fork()),
        ("lane", &|s| s.lane(true)),
        ("join", &|s| s.join()),
    ];
    for (what, call) in others {
        for (side, origin) in [(true, false), (false, true)] {
            let run = |on: bool| move |s: &mut dyn Backend| if on { call(s) } else { Ok(()) };
            let e = Fork::record(&caps, run(side), run(origin)).unwrap_err();
            assert!(e.to_string().contains(what), "{what}: {e}");
        }
    }
}

/// What [`launch`] did with the lanes of `fork`, on a backend that fails the launch `fail`.
fn launched(fork: &Fork, fail: Option<usize>) -> (Result<(), BackendError>, Vec<LaneEvent>) {
    let log = LaneLog::default();
    let mut n = 0;
    let fail_on = Box::new(move |_: &KernelCall<'_>| {
        n += 1;
        Some(n - 1) == fail
    });
    let mut backend = InterposedBackend::new(ReferenceBackend::new()).log_lanes(log.clone()).fail_on(fail_on);
    // Nothing is at the addresses: the launches are only taken down.
    backend.inner.begin_graph().unwrap();
    let ran = launch(&mut backend, |s| emit(&fork.side, s), |s| emit(&fork.origin, s));
    let log = log.lock().unwrap().clone();
    (ran, log)
}

#[test]
fn a_fork_is_joined_even_when_a_lane_fails() {
    let fork = block(1, 2, &apart);
    let events = |side: usize, origin: usize| -> Vec<LaneEvent> {
        let of = |side: bool, calls: &[OwnedCall]| calls.iter().map(|c| LaneEvent::Launch { side, family: c.family() }).collect::<Vec<_>>();
        [vec![LaneEvent::Fork], of(true, &fork.side[..side]), of(false, &fork.origin[..origin]), vec![LaneEvent::Join]].concat()
    };
    let (ran, log) = launched(&fork, None);
    ran.unwrap();
    assert_eq!(log, events(4, 6));
    // The first launch of the side, its last, the origin's first and its last.
    for (fail, side, origin) in [(0, 1, 0), (3, 4, 0), (4, 4, 1), (9, 4, 6)] {
        let (ran, log) = launched(&fork, Some(fail));
        assert!(ran.unwrap_err().to_string().contains("injected fault"), "launch {fail}");
        assert_eq!(log, events(side, origin), "launch {fail}");
    }
}

#[test]
fn lanes_overlap_on_a_device_and_not_on_the_reference() {
    let mut caps = ReferenceBackend::new().caps().clone();
    assert!(!ReferenceBackend::new().lanes_overlap());
    assert!(!InterposedBackend::new(ReferenceBackend::new()).lanes_overlap());
    caps.is_reference = false;
    assert!(Paper { caps: &caps, calls: vec![] }.lanes_overlap());
}

/// Two lanes that each write the same 128 bytes at `y` with K03.
fn both_write(y: Dev) -> Fork {
    let write = linear(1, (D, D), apart("xa"), y, SPK_EPI_NONE);
    Fork { side: vec![write], origin: vec![write] }
}

/// What 64 bits make of bytes that end beyond the last address when the sum wraps, as it does in a build
/// without overflow checks: a range that ends before it starts, and overlaps nothing, itself included.
#[test]
fn a_range_whose_end_wrapped_overlaps_nothing() {
    let (at, bytes) = (Dev::MAX - 63, 128u64);
    let wrapped = Range { res: MEMORY, start: at, end: at.wrapping_add(bytes) };
    assert_eq!(wrapped.end, 64);
    assert!(!wrapped.overlaps(&wrapped));
    assert!(!wrapped.overlaps(&Range { res: MEMORY, start: at, end: Dev::MAX }));
}

/// The same write lower down is the race it is; where its end does not fit 64 bits, the call is one of
/// which the gate knows nothing.
#[test]
fn lanes_that_write_the_same_bytes_beyond_the_last_address_are_refused() {
    assert!(matches!(both_write(apart("gdp_o")).check(), Err(Refused::Unsafe(_))));
    assert_eq!(both_write(Dev::MAX - 63).check(), Err(Refused::Unknown("K03")));
    // A size that does not fit 64 bits: 2 · (2³² − 1)² bytes.
    let huge = linear(u32::MAX, (u32::MAX, D), apart("xa"), apart("gdp_o"), SPK_EPI_NONE);
    assert_eq!(Fork { side: vec![huge], origin: vec![huge] }.check(), Err(Refused::Unknown("K03")));
    // Routes that do not fit the 32 bits a groups table is laid out in.
    let router = SpkRouterArgs { gate: matrix(EXPERTS, D), groups: apart("groups"), rows: 1 << 16, top_k: 1 << 16, ..Default::default() };
    let routed = OwnedCall::RouterTopk(router);
    assert_eq!(Fork { side: vec![routed], origin: vec![routed] }.check(), Err(Refused::Unknown("K05")));
}

/// 2¹⁶ heads of 2¹⁶ are 2³³ bytes of output, not the none that their product is in 32 bits.
#[test]
fn a_size_beyond_32_bits_is_still_the_size_of_what_a_lane_writes() {
    let attend = OwnedCall::SmqaAttend(SpkSmqaArgs { out: apart("gdp_o"), rows: 1, heads: 1 << 16, head_dim: 1 << 16, ..Default::default() });
    let fork = Fork { side: vec![attend], origin: vec![attend] };
    let (from, to) = (apart("gdp_o"), apart("gdp_o") + (1 << 33));
    assert_eq!(
        fork.check().unwrap_err().to_string(),
        format!("the origin's K12 writes memory [{from:#x}, {to:#x}), which the side's K12 writes, and nothing orders the two")
    );
}

/// A fork that races in 64 places is refused in [`SAID`] sentences and a count.
#[test]
fn a_fork_that_races_everywhere_is_refused_in_few_words() {
    let write = linear(1, (D, D), apart("xa"), apart("gdp_o"), SPK_EPI_NONE);
    for each in [1, 4, 8] {
        let fork = Fork { side: vec![write; each], origin: vec![write; each] };
        let Err(Refused::Unsafe(found)) = fork.check() else { panic!("{each} writes a lane") };
        assert_eq!(validate(&fork.lower().unwrap()).found(), each * each);
        assert_eq!(found.len(), (each * each).min(SAID + 1));
        assert!(found[..found.len().min(SAID)].iter().all(|f| f.ends_with("nothing orders the two")), "{found:?}");
        let last = if each == 8 { "and 48 more" } else { found[0].as_str() };
        assert_eq!(found.last().unwrap(), last);
    }
}

//! Nothing allocates after construction (docs/V2_SPEC_TREE.md §9). The entry points a decode step
//! calls are run under an allocator that counts what the calling thread asks of it, and the bytes
//! a structure says it holds are the bytes its constructor asked for.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::mem::size_of;

use sparkplug_spec::automaton::Occurrence;
use sparkplug_spec::batch::{Ask, BatchConfig, Coordinator, Depth, Packing, Plan};
use sparkplug_spec::coroute::{CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
use sparkplug_spec::lookup::{LookupCandidate, LookupConfig, LookupIndex};
use sparkplug_spec::projection::{chain_tokens_per_step, Drafter, Head, StepModel, Window, LINK};
use sparkplug_spec::replay::synth;
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::tree::{DraftTree, RankBy, Sources, SpkTreeWindow, TreeBuilder, TreeShape, SPK_TREE_WINDOW_BYTES};
use sparkplug_spec::verify::{
    gumbel_top_k, sample_children, DenseRows, DraftDists, Draw, Outcome, Row, Rule, SamplingParams, SparseRows, StepState, Verifier, VerifyInput,
};
use sparkplug_spec::{
    DrafterPool, HybridConfig, HybridDrafter, Lease, LookupDrafter, MtpBeside, MtpDrafts, Shape, SpecError, SuffixAutomaton, TokenId, MAX_ROWS,
};

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Counts a request of the calling thread. A thread being torn down no longer counts; nothing
/// under test runs there.
fn note(bytes: usize) {
    let _ = CALLS.try_with(|c| c.set(c.get() + 1));
    let _ = BYTES.try_with(|b| b.set(b.get() + bytes as u64));
}

struct Counting;

// SAFETY: every request goes to the system allocator unchanged; counting touches only two
// thread-local cells that need no allocation and have no destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn calls() -> u64 {
    CALLS.with(Cell::get)
}

/// Runs `f`; returns the allocations and reallocations it made, the bytes they asked for and
/// what it returned.
fn measured<R>(f: impl FnOnce() -> R) -> (u64, u64, R) {
    let (calls, bytes) = (CALLS.with(Cell::get), BYTES.with(Cell::get));
    let out = f();
    (CALLS.with(Cell::get) - calls, BYTES.with(Cell::get) - bytes, out)
}

#[test]
fn the_counter_sees_an_allocation() {
    let (n, bytes, v) = measured(|| black_box(Vec::<u64>::with_capacity(100)));
    assert_eq!((n, bytes, v.capacity()), (1, 800, 100));
    let (n, _, _) = measured(|| black_box(Box::new(1u8)));
    assert_eq!(n, 1);
    // Growth is a reallocation, and it counts.
    let mut v = Vec::<u8>::with_capacity(4);
    let (n, _, ()) = measured(|| v.extend_from_slice(&[0; 64]));
    assert!(n >= 1 && black_box(&v).len() == 64);
    assert_eq!(measured(|| black_box([0u8; 4096])[17]).0, 0, "the stack is not counted");
}

#[test]
fn a_structure_holds_the_bytes_it_reports() {
    let (_, bytes, lookup) = measured(|| LookupIndex::new(LookupConfig::default()).unwrap());
    assert_eq!((bytes, lookup.memory_bytes()), (2_621_440, 2_621_440), "65,536 tokens, three orders, two heads per token");
    let (_, bytes, hybrid) = measured(|| HybridDrafter::new(HybridConfig::default()).unwrap());
    assert_eq!((bytes, hybrid.memory_bytes()), (2_686_976, 2_686_976), "the index, and a mark for each of its tokens");
    let (_, bytes, automaton) = measured(|| SuffixAutomaton::new(1 << 16, Occurrence::Newest).unwrap());
    assert_eq!((bytes, automaton.memory_bytes()), (7_077_888, 7_077_888), "65,536 tokens");
    for streams in [1, 8] {
        let (_, bytes, pool) = measured(|| DrafterPool::new(streams, HybridConfig::default()).unwrap());
        assert_eq!(bytes as usize, pool.memory_bytes());
        let each = bytes as usize / streams - hybrid.memory_bytes();
        assert!((3_500..4_500).contains(&each), "{each} B for a stream beside its drafter's tables");
    }
    for streams in [1, 8, 16] {
        let lookup = LookupConfig { capacity: 1 << 8, ..Default::default() };
        let pool = DrafterPool::new(streams, HybridConfig { lookup, ..Default::default() }).unwrap();
        let pool_bytes = pool.memory_bytes();
        let (_, bytes, c) = measured(|| Coordinator::new(pool, BatchConfig::new(streams)).unwrap());
        assert!(bytes as usize == c.memory_bytes() - pool_bytes && bytes < 1_000 * streams as u64, "{bytes} B beside a pool of {streams}");
    }
    let (_, bytes, builder) = measured(|| TreeBuilder::new(256));
    assert_eq!((bytes, builder.memory_bytes()), (12_716, 12_716), "256 proposals per step");
    let (_, bytes, router) = measured(|| CoRouter::new(512, 10, MAX_ROWS, 16).unwrap());
    assert_eq!((bytes, router.memory_bytes()), (22_532, 22_532), "64 rows routing 10 of 512 experts");
    let (_, bytes, verifier) = measured(|| Verifier::new(512));
    assert_eq!((bytes, verifier.memory_bytes()), (18_432, 18_432), "rows of up to 512 candidates");
    // The rest are plain values: the window, its record and the outcome of a verification.
    assert_eq!((size_of::<DraftTree>(), size_of::<SpkTreeWindow>(), size_of::<Outcome>()), (1_736, SPK_TREE_WINDOW_BYTES, 504));
}

/// The host turn of the engine's decode loop (`sparkplug_core::engine::HostDrafter`): a new
/// request's prompt and what it predicts, then per step a proposal of up to 7 drafts, the feedback of
/// verification and the tokens the step emitted, for requests one after the other on the same drafter —
/// the economic policy included, whose cut reads the calibration the feedback writes.
#[test]
fn the_host_drafter_of_the_engine_allocates_nothing() {
    let step_ms: Vec<f64> = (0..8).map(|k| 17.6 + 0.9 * k as f64).collect();
    let mut drafters = [
        LookupDrafter::new(LookupConfig { capacity: 4_096, ..LookupConfig::default() }, 7).unwrap(),
        LookupDrafter::new(LookupConfig { capacity: 4_096, ..LookupConfig::default() }, 7).unwrap().economic(&step_ms).unwrap(),
    ];
    let requests = [synth::records(3, 120, 6), synth::code(4, 300), synth::quoting(5, 600, 6, 40, 0.1), synth::prose(6, 1_500)];
    for d in &mut drafters {
        let mut out = [0 as TokenId; 7];
        let (mut proposed, mut accepted) = (0usize, 0usize);
        for (recorded, prompt) in &requests {
            let (n, _, ()) = measured(|| {
                d.begin(&recorded[..*prompt]);
                d.predict(&recorded[*prompt + 9..]);
            });
            assert_eq!(n, 0, "begin and predict");
            let mut pos = *prompt;
            while pos < recorded.len() {
                let room = 7.min(recorded.len() - pos - 1);
                let (n, _, k) = measured(|| d.propose(&mut out[..room]));
                assert_eq!(n, 0, "propose at {pos}");
                let ok = out[..k].iter().zip(&recorded[pos..]).take_while(|(a, b)| a == b).count();
                let emitted = &recorded[pos..pos + ok + 1];
                let (n, _, ()) = measured(|| {
                    d.observe(ok, ok < k);
                    d.extend(emitted);
                });
                assert_eq!(n, 0, "observe and extend at {pos}");
                (proposed, accepted, pos) = (proposed + k, accepted + ok, pos + ok + 1);
            }
        }
        assert!(accepted > 1_000 && proposed > accepted, "{:?}: {accepted} of {proposed} drafts accepted", d.policy());
    }
}

/// The same turn with the hybrid drafter (§7.4), and what it is asked beside the MTP drafter: how
/// deep that one drafts, whether it makes drafts up behind a step, and what came of them.
#[test]
fn the_hybrid_drafter_allocates_nothing() {
    let lookup = LookupConfig { capacity: 4_096, ..LookupConfig::default() };
    let (_, bytes, mut d) = measured(|| HybridDrafter::new(HybridConfig { lookup, ..Default::default() }).unwrap());
    assert_eq!((bytes as usize, d.memory_bytes()), (d.memory_bytes(), d.copies().index().memory_bytes() + 4_096), "the index and a mark per token");
    let mut requests = vec![synth::records(3, 120, 6), synth::code(4, 300), synth::quoting(5, 600, 6, 40, 0.1), synth::prose(6, 1_500)];
    // One that predicts its answer, but for the first tokens, and more than the ring takes behind them.
    requests.push(synth::prose(7, 1_500));
    let (_, _, longer) = measured(|| [&requests[4].0[requests[4].1 + 9..], &[1; 4_096]].concat());
    let mut out = [0 as TokenId; 7];
    let (mut proposed, mut accepted, mut behind) = (0usize, 0usize, 0usize);
    for (r, (recorded, prompt)) in requests.iter().enumerate() {
        let (n, _, ()) = measured(|| {
            d.begin(&recorded[..*prompt]);
            d.predict(if r == 4 { &longer } else { &[] });
        });
        assert_eq!(n, 0, "begin and predict");
        let (mut pos, mut at_hand) = (*prompt, 2);
        while pos < recorded.len() {
            let room = 7.min(recorded.len() - pos - 1);
            // One request runs without the MTP drafter.
            let mtp = (r != 3).then_some(MtpBeside { at_hand, most: 2 });
            let (n, _, k) = measured(|| d.propose(mtp, &mut out[..room]));
            assert_eq!(n, 0, "propose at {pos}");
            let ok = out[..k].iter().zip(&recorded[pos..]).take_while(|(a, b)| a == b).count();
            let emitted = &recorded[pos..pos + ok + 1];
            let (n, _, made) = measured(|| {
                if k == 0 {
                    d.observe_mtp(pos % 3, pos % 3 < at_hand);
                }
                d.extend(emitted);
                match (mtp, k) {
                    (None, _) => 0,
                    (_, 0) => d.mtp_drafts(2),
                    _ => d.mtp_on_demand(2),
                }
            });
            assert_eq!(n, 0, "the feedback at {pos}");
            behind += (k > 0 && made > 0) as usize;
            (proposed, accepted, pos, at_hand) = (proposed + k, accepted + ok, pos + ok + 1, made);
        }
    }
    assert!(accepted > 700 && proposed > accepted && behind > 50, "{accepted} of {proposed} drafts accepted, MTP drafts on demand {behind} times");
    let (recorded, prompt) = &requests[4];
    let (n, _, came) = measured(|| d.copies().trace().predicted());
    assert!(n == 0 && came.accepted as usize > (recorded.len() - prompt) * 9 / 10 && came.accepted + came.rejected == longer.len() as u64, "{came:?}");
}

/// The same turn where the drafter is told the MTP drafts and its windows take every shape (§4.5):
/// chains that start with them, and trees.
#[test]
fn windows_of_every_shape_allocate_nothing() {
    let lookup = LookupConfig { capacity: 4_096, ..LookupConfig::default() };
    let requests = [synth::records(3, 120, 6), synth::code(4, 600), synth::quoting(5, 600, 6, 40, 0.1), synth::prose(6, 3_000)];
    let mut tree = DraftTree::new(0);
    for shape in [Shape::Joined, Shape::Tree] {
        let (_, bytes, mut d) = measured(|| HybridDrafter::new(HybridConfig { lookup, shape, ..Default::default() }).unwrap());
        assert_eq!(bytes as usize, d.memory_bytes(), "{shape:?}");
        let (mut windows, mut branched, mut accepted) = (0usize, 0usize, 0usize);
        for (recorded, prompt) in &requests {
            let (n, _, ()) = measured(|| {
                d.begin(&recorded[..*prompt]);
                d.predict(&recorded[*prompt + 9..prompt + 60]);
            });
            assert_eq!(n, 0, "begin and predict");
            let mut pos = *prompt;
            while pos < recorded.len() {
                let room = 7.min(recorded.len() - pos - 1);
                // The first MTP draft is right two times in three, the second never.
                let at_hand = [recorded[pos] + (pos % 3 == 0) as TokenId, TokenId::MAX];
                let mtp = Some(MtpDrafts { tokens: &at_hand, most: 2 });
                let (n, _, k) = measured(|| match shape {
                    Shape::Tree => d.propose_tree(mtp, room, &mut tree),
                    _ => {
                        let mut out = [0 as TokenId; 7];
                        let k = d.propose_chain(mtp, &mut out[..room]);
                        tree = DraftTree::chain(recorded[pos - 1], &out[..k]).unwrap();
                        k
                    }
                });
                assert_eq!(n, 0, "{shape:?}: propose at {pos}");
                let (mut row, mut ok) = (0, 0);
                while let Some(next) = tree.child_with_token(row, recorded[pos + ok]) {
                    (row, ok) = (next, ok + 1);
                }
                let (n, _, _) = measured(|| {
                    if k == 0 {
                        d.observe_mtp(ok, true);
                    }
                    d.extend(&recorded[pos..=pos + ok]);
                    d.mtp_on_demand(2)
                });
                assert_eq!(n, 0, "{shape:?}: the feedback at {pos}");
                (windows, branched, accepted, pos) = (windows + (k > 0) as usize, branched + (tree.jumps() > 0) as usize, accepted + ok, pos + ok + 1);
            }
        }
        assert!(windows > 500 && accepted > 1_000, "{shape:?}: {windows} windows, {accepted} drafts accepted");
        assert!((branched > 50) == (shape == Shape::Tree), "{shape:?}: {branched} of {windows} windows branched");
    }
}

/// A batch from its first stream to its last (§7.6): admissions into used slots, steps planned over
/// whoever is there, what they emitted, streams that end and streams that are evicted.
#[test]
fn a_batch_allocates_nothing() {
    let hybrid = HybridConfig { lookup: LookupConfig { capacity: 4_096, ..LookupConfig::default() }, ..Default::default() };
    let texts: Vec<_> =
        (0..10).flat_map(|i| [synth::records(i, 40, 6), synth::code(i, 200), synth::quoting(i, 400, 4, 40, 0.1), synth::prose(i, 800)]).collect();
    let policies =
        [(Packing::Uniform, Depth::Searched), (Packing::Ragged, Depth::Searched), (Packing::Uniform, Depth::Priced), (Packing::Uniform, Depth::Full)];
    for (packing, depth) in policies {
        const STREAMS: usize = 16;
        let (_, bytes, mut c) = measured(|| {
            let pool = DrafterPool::new(STREAMS, hybrid).unwrap();
            Coordinator::new(pool, BatchConfig { packing, depth, ..BatchConfig::new(STREAMS) }).unwrap()
        });
        assert_eq!(bytes as usize, c.memory_bytes(), "{packing:?}, {depth:?}");
        let mut plan = Plan::new(STREAMS);
        // Of each stream: its text, its drafter, the position of its next token, and its MTP drafts.
        let mut streams: [Option<(usize, Option<Lease>, usize)>; STREAMS] = [None; STREAMS];
        let mut made = [[TokenId::MAX; 2]; STREAMS];
        let (mut next, mut steps, mut lookup, mut mtp, mut evicted) = (0, 0usize, 0usize, 0usize, 0usize);
        while next < texts.len() || streams.iter().any(Option::is_some) {
            let (n, _, ()) = measured(|| {
                for s in &mut streams {
                    // Every third step a slot may be taken again, so that batches of all sizes run.
                    if s.is_none() && next < texts.len() && steps % 3 == 0 {
                        let (tokens, prompt) = &texts[next];
                        let lease = c.pool_mut().admit(&tokens[..*prompt]).unwrap();
                        // Every other one predicts its answer, or somebody else's.
                        if next % 2 == 0 {
                            c.pool_mut().get_mut(lease).unwrap().predict(&texts[next + next % 4 / 2].0[*prompt..]);
                        }
                        *s = Some((next, Some(lease), *prompt));
                        next += 1;
                        break;
                    }
                }
                if steps % 97 == 96 {
                    let lost = c.pool_mut().evict_idle();
                    for (_, lease, _) in streams.iter_mut().flatten() {
                        *lease = lease.filter(|l| Some(*l) != lost);
                    }
                    evicted += 1;
                }
                let mut asks = [Ask { lease: None, class: 0, room: 0, mtp: None }; STREAMS];
                let mut of = [0; STREAMS];
                let mut n = 0;
                for (i, (s, made)) in streams.iter().zip(&mut made).enumerate() {
                    let Some((text, lease, at)) = *s else { continue };
                    let ahead = &texts[text].0[at..];
                    // The first draft is right two times in three, the second never.
                    made[0] = ahead[0] + (at % 3 == 0) as TokenId;
                    let left = ahead.len() - 1;
                    asks[n] = Ask {
                        lease,
                        class: (text % 5 == 0) as u32,
                        room: left.min(7),
                        mtp: Some(MtpDrafts { tokens: &made[..left.min(2)], most: left.min(2) }),
                    };
                    of[n] = i;
                    n += 1;
                }
                c.plan(&asks[..n], &mut plan).unwrap();
                for p in plan.programs() {
                    for e in plan.entries(p) {
                        let s = &mut streams[of[e.ask]];
                        let (text, lease, at) = s.as_mut().unwrap();
                        let ahead = &texts[*text].0[*at..];
                        let ok = e.window.tokens[..e.window.drafts].iter().zip(ahead).take_while(|(a, b)| a == b).count();
                        *(if e.copies() { &mut lookup } else { &mut mtp }) += ok;
                        *at += ok + 1;
                        let ended = ok + 1 == ahead.len();
                        if let Some(lease) = *lease {
                            c.extend(lease, &ahead[..=ok]).unwrap();
                            if ended {
                                c.pool_mut().release(lease).unwrap();
                            }
                        }
                        if ended {
                            *s = None;
                        }
                    }
                }
            });
            assert_eq!(n, 0, "{packing:?}, {depth:?}: step {steps}");
            steps += 1;
        }
        assert!(steps > 1_000 && lookup > 5_000 && mtp > 1_000 && evicted > 10, "{steps} steps, {lookup} and {mtp} drafts accepted, {evicted} evicted");
        assert_eq!(c.pool().held(), 0);
    }
}

/// The automaton the index is compared with (§3.5).
#[test]
fn the_suffix_automaton_allocates_nothing() {
    let (recorded, _) = synth::code(4, 600);
    let (_, bytes, mut a) = measured(|| SuffixAutomaton::new(recorded.len(), Occurrence::Newest).unwrap());
    assert_eq!(bytes as usize, a.memory_bytes());
    let mut out = [0 as TokenId; 7];
    for _ in 0..2 {
        let (n, _, drafted) = measured(|| {
            a.clear();
            let mut drafted = 0;
            for &t in &recorded {
                a.push(t).unwrap();
                drafted += a.longest_match().map_or(0, |m| a.continuation(&m, &mut out));
            }
            drafted
        });
        assert_eq!(n, 0);
        assert!(drafted > recorded.len(), "{drafted} drafts");
    }
}

const CANDS: usize = 8;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;

/// The trunk of the decode loop recites a recorded sequence by position: at every row the candidates
/// are the token the recording has at the position being sampled, strongly preferred, and seven others.
fn trunk_rows(recorded: &[TokenId], tree: &DraftTree, position: u64, ids: &mut [TokenId], logits: &mut [f32], counts: &mut [u32]) {
    for r in 0..tree.rows() {
        let truth = recorded[(position as usize + tree.depth(r) + 1) % recorded.len()];
        for c in 0..CANDS {
            ids[r * CANDS + c] = truth + c as TokenId;
            logits[r * CANDS + c] = if c == 0 { 5.0 } else { 2.0 - 0.25 * c as f32 };
        }
        counts[r] = CANDS as u32;
    }
}

/// Router logits of one latent MoE: a row routes by its token, wherever it stands.
fn route_by_token(tree: &DraftTree, out: &mut [f32]) {
    for r in 0..tree.rows() {
        let mut rng = SplitMix64(tree.token(r) as u64 * 0x9E37_79B9 + 1);
        for x in &mut out[r * EXPERTS..(r + 1) * EXPERTS] {
            *x = (rng.unit() * 8.0 - 4.0) as f32;
        }
    }
}

#[derive(Debug, Default)]
struct Seen {
    emitted: usize,
    accepted: usize,
    lookup_steps: usize,
    drafts: usize,
    jumps: usize,
    dropped: u32,
    trimmed: u32,
    moves: usize,
    checkpoints: usize,
    live_cuts: usize,
    leaves: usize,
    step_ms: f64,
}

#[test]
fn a_decode_loop_allocates_nothing() {
    const STEPS: usize = 2_000;
    let (recorded, prompt) = synth::records(5, 400, 8);
    let at = |position: u64| recorded[position as usize % recorded.len()];

    // What a sequence needs, built once.
    let mut lookup = LookupIndex::new(LookupConfig { capacity: 4_096, ..LookupConfig::default() }).unwrap();
    let mut builder = TreeBuilder::new(256);
    let mut tree = DraftTree::new(0);
    let mut router = CoRouter::new(EXPERTS, TOP_K, MAX_ROWS, 16).unwrap();
    let mut verifier = Verifier::new(CANDS);
    let shape = TreeShape::optimal(10, &[0.7, 0.2, 0.05]).unwrap();
    let mut window = SpkTreeWindow::zeroed();
    let mut window_bytes = vec![0u8; SPK_TREE_WINDOW_BYTES];
    let mut mask_bytes = vec![0u8; MAX_ROWS * MAX_ROWS];
    let mut mask_additive = vec![0f32; MAX_ROWS * MAX_ROWS];
    let mut router_logits = vec![0f32; MAX_ROWS * EXPERTS];
    let bias = vec![0f32; EXPERTS];
    let mut groups = vec![0u8; 4 * (1 + 2 * (EXPERTS + (MAX_ROWS * TOP_K).div_ceil(16)) + 3 * (EXPERTS * 32 + MAX_ROWS * TOP_K))];
    let mut ids: Vec<TokenId> = vec![0; MAX_ROWS * CANDS];
    let mut logits = vec![0f32; MAX_ROWS * CANDS];
    let mut counts = vec![0u32; MAX_ROWS];
    let mut sampled: [TokenId; MAX_ROWS] = [0; MAX_ROWS];
    let mut leaves = [builder.root(); 8];
    let policies = [
        CoRoutePolicy::Exact,
        CoRoutePolicy::DropRows { max_experts: 40 },
        CoRoutePolicy::DropByValue { experts_per_token: 12.0 },
        CoRoutePolicy::TrimRoutes { max_experts: 40, min_keep: 6 },
    ];
    lookup.extend(&recorded[..prompt]);
    let mut state = StepState { position: prompt as u64 - 1, ring_base: 0, ring_entries: MAX_ROWS as u32 + 1, checkpoint_grid: 64 };
    let mut last = recorded[prompt - 1];
    let memory = (lookup.memory_bytes(), builder.memory_bytes(), router.memory_bytes(), verifier.memory_bytes());

    let mut seen = Seen::default();
    let mut by_stage = [0u64; 6];
    let mut mark = calls();
    macro_rules! stage {
        ($i:expr) => {{
            let now = calls();
            by_stage[$i] += now - mark;
            mark = now;
        }};
    }
    for step in 0..STEPS {
        let p = state.position;
        // 1. Drafts: the lookup drafter, a drafter that proposes the recording two tokens ahead with
        //    alternatives, and a block drafter.
        builder.begin(last);
        let found = lookup.propose(&mut builder, 7, 1 + step % 3);
        let deepest = builder.add_chain(builder.root(), &[(at(p + 1), 0.6), (at(p + 2), 0.5)], Sources::MTP);
        builder.add_child(builder.root(), at(p + 1) + 1, 0.15, Sources::EAGLE);
        builder.add_child(deepest, at(p + 3), 0.3, Sources::EAGLE);
        let levels: [&[(TokenId, f32)]; 2] = [&[(at(p + 1), 0.5), (at(p + 1) + 2, 0.2)], &[(at(p + 2), 0.4), (at(p + 2) + 3, 0.1)]];
        builder.add_lattice(builder.root(), &levels, 4, Sources::DFLASH);
        seen.leaves += builder.best_leaves(&mut leaves);
        stage!(0);

        // 2. The window, by each way of building one, and the records a device reads.
        seen.drafts += match step % 4 {
            0 => builder.build_dynamic(12, 0.01, &mut tree),
            1 => builder.build_chain(7, &mut tree),
            2 => builder.build_static(&shape, RankBy::Confidence, &mut tree),
            _ => {
                builder.rank(12, 0.0);
                let (k, _) = StepModel::REFERENCE.best_ranked_prefix(&builder, Drafter::None, Head::Screen);
                builder.build(k, &mut tree)
            }
        };
        tree.validate().unwrap();
        tree.fill_window(u64::MAX, &mut window);
        window.write_le(&mut window_bytes).unwrap();
        tree.write_mask_bytes(&mut mask_bytes).unwrap();
        tree.write_mask_additive(&mut mask_additive).unwrap();
        seen.jumps += tree.jumps();
        stage!(1);

        // 3. The routes of one latent MoE, planned under each policy in turn.
        let rows = tree.rows();
        route_by_token(&tree, &mut router_logits);
        router.route(&router_logits[..rows * EXPERTS], &bias, &RouterConfig::NEMOCHONK, rows).unwrap();
        let report = router.plan(&tree, u64::MAX, policies[step / 4 % 4], 0, ExpertFormat::W25).unwrap();
        router.write_groups(&mut groups).unwrap();
        let live = router.live_out() & !router.altered();
        seen.dropped += report.dropped_rows;
        seen.trimmed += report.trimmed_routes;
        stage!(2);

        // 4. Verification, as the host walks it and as a graph that samples every row has it.
        trunk_rows(&recorded, &tree, p, &mut ids, &mut logits, &mut counts);
        let target = SparseRows { ids: &ids, logits: &logits, counts: &counts[..rows], stride: CANDS };
        let draw = if step % 2 == 0 { Draw::InverseCdf } else { Draw::GumbelMax };
        let params = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.005, seed: 11, draw };
        let input = VerifyInput { params, rule: Rule::Equality, stop_ids: &[u32::MAX], max_emit: 8, live, state };
        let out = verifier.verify(&tree, &target, &input).unwrap();
        verifier.sample_rows(&tree, &target, &params, p, live, &mut sampled).unwrap();
        assert!(Verifier::commit(&tree, &sampled, &input).unwrap() == out);
        stage!(3);

        // 5. Commit: the index takes what was emitted, the calibrator what was accepted.
        lookup.extend(out.emitted());
        if let Some(m) = found {
            let accepted = out.path()[1..].iter().take_while(|&&r| tree.sources(r as usize).contains(Sources::LOOKUP)).count();
            lookup.observe_chain(m.len, accepted, accepted == out.accepted());
            seen.lookup_steps += 1;
        }
        seen.checkpoints += out.checkpoints().count();
        seen.moves += out.rollback.moves().len();
        seen.live_cuts += out.live_cut as usize;
        seen.emitted += out.n_emit();
        seen.accepted += out.accepted();
        (state.position, state.ring_base, last) = (out.rollback.position, out.rollback.ring_base, out.bonus());
        stage!(4);

        // 6. What the step costs with the union the planner counted.
        seen.step_ms += StepModel::REFERENCE.step_ms(&Window::of(&tree).with_experts(report.union_experts as f64), Drafter::None, Head::Screen);
        stage!(5);
    }
    assert_eq!(by_stage, [0; 6], "allocations while drafting, building, routing, verifying, committing, costing");
    assert_eq!(memory, (lookup.memory_bytes(), builder.memory_bytes(), router.memory_bytes(), verifier.memory_bytes()));
    // The loop did what a decode loop does.
    assert!(seen.lookup_steps > STEPS / 4 && seen.accepted > STEPS && seen.drafts > 4 * STEPS, "{seen:?}");
    assert!(seen.jumps > 0 && seen.dropped > 0 && seen.trimmed > 0 && seen.live_cuts > 0 && seen.leaves > 0, "{seen:?}");
    assert!(seen.moves > 0 && seen.checkpoints >= seen.emitted / 64 && seen.step_ms > 0.0, "{seen:?}");
    assert_eq!(state.position, prompt as u64 - 1 + seen.emitted as u64);
}

/// What a sampling drafter declares to the rejection rule.
struct Declared {
    ids: [[TokenId; 8]; MAX_ROWS],
    weights: [[f32; 8]; MAX_ROWS],
    n: [usize; MAX_ROWS],
    deterministic: [usize; MAX_ROWS],
}

impl Declared {
    fn set(&mut self, row: usize, dist: &[(TokenId, f32)], deterministic: usize) {
        for (i, &(id, w)) in dist.iter().enumerate() {
            (self.ids[row][i], self.weights[row][i]) = (id, w);
        }
        (self.n[row], self.deterministic[row]) = (dist.len(), deterministic);
    }
}

impl DraftDists for Declared {
    fn dist(&self, row: usize) -> Option<(&[TokenId], &[f32])> {
        (self.n[row] > 0).then(|| (&self.ids[row][..self.n[row]], &self.weights[row][..self.n[row]]))
    }
    fn deterministic(&self, row: usize) -> usize {
        self.deterministic[row]
    }
}

#[test]
fn the_rejection_rule_and_its_drafter_allocate_nothing() {
    const V: usize = 64;
    const SEED: u64 = 21;
    let mut rng = SplitMix64(9);
    let mut data = vec![0f32; 8 * V];
    let mut view = vec![0f32; V];
    let mut declared = Box::new(Declared { ids: [[0; 8]; MAX_ROWS], weights: [[0.0; 8]; MAX_ROWS], n: [0; MAX_ROWS], deterministic: [0; MAX_ROWS] });
    let mut tree = DraftTree::new(0);
    let mut verifier = Verifier::new(V);
    let mut state = StepState { position: 0, ring_base: 0, ring_entries: 9, checkpoint_grid: 16 };
    let (mut accepted, mut deep, mut moves, mut rows) = (0usize, 0usize, 0usize, 0usize);
    let (n, _, ()) = measured(|| {
        let mut top = [(0, 0.0f32); 8];
        let mut kids: [TokenId; 2] = [0; 2];
        let mut root = 0;
        for _ in 0..2_000 {
            for x in data.iter_mut() {
                *x = (rng.normal() * 2.0) as f32;
            }
            let p = state.position;
            tree.reset(root);
            // Row 0: the drafter's most probable token, then two draws from what it declares.
            // The drafter sees the trunk's logits through noise.
            for (v, &x) in view.iter_mut().zip(&data[..V]) {
                *v = x + (rng.normal() * 0.3) as f32;
            }
            gumbel_top_k(Row::Dense(&view), 0.0, SEED, p + 1, &mut top[..1]);
            let best = top[0].0;
            let first = tree.push(0, best, 0.5, Sources::MTP).unwrap();
            let n = gumbel_top_k(Row::Dense(&view), 0.9, SEED, p + 1, &mut top);
            declared.set(0, &top[..n], 1);
            let drawn = sample_children(&declared.ids[0][..n], &declared.weights[0][..n], &[best], SEED, p + 1, &mut kids);
            for &t in &kids[..drawn] {
                tree.push(0, t, 0.2, Sources::MTP).unwrap();
            }
            // Below the first child: two draws.
            for (v, &x) in view.iter_mut().zip(&data[first * V..(first + 1) * V]) {
                *v = x + (rng.normal() * 0.3) as f32;
            }
            let n = gumbel_top_k(Row::Dense(&view), 0.9, SEED, p + 2, &mut top);
            declared.set(first, &top[..n], 0);
            let drawn = sample_children(&declared.ids[first][..n], &declared.weights[first][..n], &[], SEED, p + 2, &mut kids);
            for &t in &kids[..drawn] {
                tree.push(first, t, 0.3, Sources::MTP).unwrap();
            }
            let params = SamplingParams { temperature: 0.9, top_p: 0.95, seed: SEED, ..SamplingParams::default() };
            let input = VerifyInput { params, rule: Rule::Residual(&*declared), stop_ids: &[], max_emit: MAX_ROWS, live: u64::MAX, state };
            let out = verifier.verify(&tree, &DenseRows { data: &data, vocab: V }, &input).unwrap();
            accepted += out.accepted();
            deep += (out.accepted() == 2) as usize;
            moves += out.rollback.moves().len();
            rows += tree.rows();
            (state.position, state.ring_base, root) = (out.rollback.position, out.rollback.ring_base, out.bonus());
        }
    });
    assert_eq!(n, 0, "allocations in 2,000 steps of the rejection rule");
    assert!(rows == 6 * 2_000 && accepted > 800 && deep > 100 && moves > 100, "{rows} rows, {accepted} accepted, {deep} steps two deep, {moves} moves");
}

#[test]
fn the_other_entry_points_allocate_nothing() {
    let (recorded, prompt) = synth::quoting(3, 600, 6, 24, 0.0);
    let mut lookup = LookupIndex::new(LookupConfig { capacity: 1_024, ..LookupConfig::default() }).unwrap();
    let mut verifier = Verifier::new(64);
    let mut router = CoRouter::new(64, 8, 8, 16).unwrap();
    let cfg = RouterConfig { prune: true, min_k: 4, cum_mass: 0.9, routed_scale: 1.0 };
    let mut rng = SplitMix64(4);
    let logits: Vec<f32> = (0..8 * 64).map(|_| rng.normal() as f32).collect();
    let bias = vec![0f32; 64];
    router.route(&logits, &bias, &cfg, 8).unwrap();
    let (route_ids, route_weights) = (router.routes().0.to_vec(), router.routes().1.to_vec());

    let (n, _, hits) = measured(|| {
        // The lookup index: queries of every kind, an answer asked for again, a new request.
        let mut hits = 0u32;
        let mut cands = [LookupCandidate { token: 0, len: 0, count: 0, source: 0, conf: 0.0 }; 4];
        let mut chain = [(0, 0.0f32); 16];
        let mut copy: [TokenId; 16] = [0; 16];
        lookup.extend(&recorded[..prompt]);
        for &t in &recorded[prompt..] {
            if let Some(m) = lookup.longest_match() {
                hits += (lookup.continuation(&m, &mut copy) == 16 && lookup.draft(&mut chain) == 16 && chain[0].0 == copy[0]) as u32;
            }
            hits += (lookup.candidates(&mut cands) > 0) as u32;
            lookup.push(t);
        }
        lookup.truncate(prompt as u64).unwrap();
        lookup.extend(&recorded[prompt..]);
        assert_eq!((lookup.len(), lookup.token(prompt as u64)), (recorded.len() as u64, Some(recorded[prompt])));
        lookup.clear();
        lookup.extend(&recorded);
        assert!(matches!(lookup.truncate(u64::MAX), Err(SpecError::Config(_))));

        // Trees are values.
        let chain = DraftTree::chain(1, &[2, 3, 4]).unwrap();
        let tree = DraftTree::from_parents(1, &[2, 3, 4, 5], &[0, 0, 1, 1]).unwrap();
        let mut path = [0u8; MAX_ROWS];
        assert_eq!((tree.path(4, &mut path), tree.subtree(1), tree.close_live(0b1_0101), tree.child_with_token(0, 3)), (3, 0b1_1010, 0b101, Some(2)));
        assert!(chain.is_chain() && tree.leaves() == 3 && tree.expected_accepted() == 4.0);
        let mut full = DraftTree::new(0);
        for i in 0..MAX_ROWS - 1 {
            full.push(i, i as TokenId + 1, 1.0, Sources::OTHER).unwrap();
        }
        assert!(matches!(full.push(0, 99, 1.0, Sources::OTHER), Err(SpecError::Capacity(_))));

        // One row of the trunk, sampled and described.
        let row = Row::Dense(&logits[..64]);
        let params = SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.9, min_p: 0.01, seed: 5, draw: Draw::InverseCdf };
        let (mut kept_ids, mut kept_probs): ([TokenId; 64], [f64; 64]) = ([0; 64], [0.0; 64]);
        let kept = verifier.kept_distribution(row, &params, &mut kept_ids, &mut kept_probs).unwrap();
        let y = verifier.sample_row(row, &params, 3).unwrap();
        assert!(kept_ids[..kept].contains(&y) && (kept_probs[..kept].iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(verifier.sample_row(row, &SamplingParams::greedy(), 3).unwrap(), kept_ids[0]);
        assert!(matches!(verifier.sample_row(Row::Dense(&[]), &params, 3), Err(SpecError::Rows(_))));
        // The coupled drafter under the same truncation: given that row, its first draft is the sample.
        let coupled = SamplingParams { draw: Draw::GumbelMax, ..params };
        let mut drafts = [(0, 0.0f32); 4];
        let drafted = verifier.coupled_drafts(row, &coupled, 3, &mut drafts).unwrap();
        assert!(drafted > 0 && drafts[0].0 == verifier.sample_row(row, &coupled, 3).unwrap());
        let state = StepState { position: 0, ring_base: 0, ring_entries: 5, checkpoint_grid: 64 };
        let input = VerifyInput { params, rule: Rule::Equality, stop_ids: &[], max_emit: 4, live: u64::MAX, state };
        assert!(matches!(verifier.verify(&tree, &DenseRows { data: &logits, vocab: 64 }, &input), Err(SpecError::Ring(_))));

        // Routes selected elsewhere, planned and read back.
        router.set_routes(&route_ids, &route_weights, 8).unwrap();
        let wide = DraftTree::chain(0, &[1, 2, 3, 4, 5, 6, 7]).unwrap();
        let report = router.plan(&wide, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::Trellis(5)).unwrap();
        let entries: usize = (0..router.union().len()).map(|u| router.entries(u).0.len()).sum();
        assert_eq!((entries, router.report().routes, router.planned_routes().0.len(), router.gather().len()), (report.routes as usize, report.routes, 64, 64));
        assert!(matches!(router.route(&logits[..10], &bias, &cfg, 8), Err(SpecError::Rows(_))));

        // The step model.
        let m = StepModel::REFERENCE;
        let w = Window::of(&tree);
        let mtp = Drafter::Mtp { steps: 2 };
        black_box((m.cost(&w, mtp, Head::Screen).total_mb(), m.step_ms(&w, Drafter::None, Head::Full), m.tp2_step_ms(&w, mtp, Head::Screen, &LINK)));
        black_box((m.experts_per_token(19.31, 2.143), m.best_prefix(&[0.9, 0.8, 0.7], Drafter::None, Head::Screen), chain_tokens_per_step(&[0.9, 0.9])));
        hits
    });
    assert_eq!(n, 0, "allocations outside the decode loop");
    assert!(hits > 100, "{hits} queries answered");
}

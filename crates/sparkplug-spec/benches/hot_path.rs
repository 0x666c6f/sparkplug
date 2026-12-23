//! Host-side cost of the per-step entry points (docs/V2_SPEC_TREE.md §9): `cargo bench -p
//! sparkplug-spec`. A CPU benchmark; nothing here touches a device. Each line is the median and
//! the best of seven timings, in nanoseconds per call.
use std::hint::black_box;
use std::time::Instant;

use sparkplug_spec::automaton::{Occurrence, SuffixAutomaton};
use sparkplug_spec::coroute::{CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
use sparkplug_spec::lookup::{LookupConfig, LookupIndex};
use sparkplug_spec::replay::synth;
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::tree::{DraftTree, Sources, SpkTreeWindow, TreeBuilder};
use sparkplug_spec::verify::{gumbel_top_k, sample_children, DraftDists, Row, Rule, SamplingParams, SparseRows, StepState, Verifier, VerifyInput};
use sparkplug_spec::{HybridConfig, HybridDrafter, MtpDrafts, Shape, TokenId, MAX_ROWS};

const EXPERTS: usize = 512;
const TOP_K: usize = 10;
const BLOCKS: usize = 28;

/// Times `f(state, i)` for `i` in `0..iters` on a fresh `setup()`, seven times over. Prints the
/// median and the best ns per call; returns the median and the last state.
fn bench<S>(name: &str, iters: u64, mut setup: impl FnMut() -> S, mut f: impl FnMut(&mut S, u64)) -> (f64, S) {
    let mut ns = [0.0f64; 7];
    let mut last = None;
    for t in ns.iter_mut() {
        let mut state = setup();
        let start = Instant::now();
        for i in 0..iters {
            f(&mut state, i);
        }
        *t = start.elapsed().as_nanos() as f64 / iters as f64;
        last = Some(state);
    }
    ns.sort_by(f64::total_cmp);
    println!("{name:<62} {:>11.1} {:>11.1}", ns[3], ns[0]);
    (ns[3], last.expect("seven runs"))
}

/// Candidate rows as K13 hands them over: `cands` per row, the fourth of them clearly preferred.
fn candidate_rows(rows: usize, cands: usize, seed: u64) -> (Vec<TokenId>, Vec<f32>, Vec<u32>) {
    let mut rng = SplitMix64(seed);
    let mut ids = Vec::with_capacity(rows * cands);
    let mut logits = Vec::with_capacity(rows * cands);
    for r in 0..rows {
        for c in 0..cands {
            ids.push((r * 1_000 + c * 7) as TokenId);
            logits.push(if c == 3 { 9.0 } else { (rng.normal() * 1.5) as f32 });
        }
    }
    (ids, logits, vec![cands as u32; rows])
}

/// Router logits in which the rows of a window share most of what they prefer.
fn router_logits(rows: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64(seed);
    let shared: Vec<f64> = (0..EXPERTS).map(|_| rng.normal() * 1.5).collect();
    (0..rows * EXPERTS).map(|i| (shared[i % EXPERTS] + rng.normal()) as f32).collect()
}

struct Declared {
    ids: [TokenId; 8],
    weights: [f32; 8],
    n: usize,
}

impl DraftDists for Declared {
    fn dist(&self, row: usize) -> Option<(&[TokenId], &[f32])> {
        (row == 0).then(|| (&self.ids[..self.n], &self.weights[..self.n]))
    }
}

struct Listed<'a>(&'a [TokenId], &'a [f32]);

impl DraftDists for Listed<'_> {
    fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
        Some((self.0, self.1))
    }
}

fn fresh_index(prompt: &[TokenId]) -> LookupIndex {
    let mut ix = LookupIndex::new(LookupConfig::default()).unwrap();
    ix.extend(prompt);
    ix
}

/// Two MTP drafts for the tokens `ahead`: the first is right every other time.
fn mtp_drafts(ahead: &[TokenId], at: usize) -> [TokenId; 2] {
    [if at & 1 == 1 { ahead[0] } else { TokenId::MAX }, TokenId::MAX]
}

/// A request on the hybrid drafter, step after step, where the drafter picks the windows itself: `text` is its
/// prompt and then the tokens it emits. What the engine asks of it instead is in [`batches`].
struct Turns<'a> {
    drafter: HybridDrafter,
    text: &'a [TokenId],
    at: usize,
    at_hand: usize,
    window: DraftTree,
    lookup_steps: u64,
    tokens: u64,
}

impl<'a> Turns<'a> {
    fn new(text: &'a [TokenId], prompt: usize, shape: Shape) -> Self {
        let mut drafter = HybridDrafter::new(HybridConfig { shape, ..Default::default() }).unwrap();
        drafter.begin(&text[..prompt]);
        Turns { drafter, text, at: prompt, at_hand: 2, window: DraftTree::new(0), lookup_steps: 0, tokens: 0 }
    }

    /// Everything the host does for the drafter in one step.
    fn step(&mut self) {
        let ahead = &self.text[self.at..];
        let drafts = mtp_drafts(ahead, self.at);
        let mtp = Some(MtpDrafts { tokens: &drafts[..self.at_hand], most: 2 });
        let mut out = [0; 7];
        let (n, mut accepted) = if self.drafter.config().shape == Shape::Tree {
            let n = self.drafter.propose_tree(mtp, 7, &mut self.window);
            let (mut row, mut accepted) = (0, 0);
            while let Some(next) = self.window.child_with_token(row, ahead[accepted]).filter(|_| n > 0) {
                (row, accepted) = (next, accepted + 1);
            }
            (n, accepted)
        } else {
            let n = self.drafter.propose_chain(mtp, &mut out);
            (n, out[..n].iter().zip(ahead).take_while(|(a, b)| a == b).count())
        };
        if n == 0 {
            accepted = (self.at & 1).min(self.at_hand);
            self.drafter.observe_mtp(accepted, accepted < self.at_hand);
        }
        self.drafter.extend(&ahead[..=accepted]);
        self.at_hand = if n > 0 { self.drafter.mtp_on_demand(2) } else { self.drafter.mtp_drafts(2) };
        self.at += accepted + 1;
        self.lookup_steps += (n > 0) as u64;
        self.tokens += accepted as u64 + 1;
    }
}

/// The engine's plan for the steps of a batch: what its host does for the drafts of all streams, the drafters
/// included (`sparkplug_core::engine::window`, `sparkplug_core::engine::batch`). A quarter of the requests is
/// of every kind of text.
#[cfg(feature = "engine")]
fn batches() {
    use sparkplug_core::engine::StepCosts;
    use sparkplug_spec::replay::{replay_engine, Request, StandIn, Steps};

    const REQUESTS: u64 = 32;
    let texts: Vec<_> = (0..REQUESTS)
        .map(|i| match i % 4 {
            0 => synth::records(i, 200, 8),
            1 => synth::quoting(i, 2_000, 40, 48, 0.02),
            2 => synth::code(i, 1_000),
            _ => synth::prose(i, 2_500),
        })
        .collect();
    let requests: Vec<Request<'_>> = texts.iter().map(|(tokens, prompt)| Request::new(tokens, *prompt)).collect();
    // Drafters that are there already, as the engine's are: a new one costs its tables.
    let proto = HybridDrafter::new(HybridConfig::default()).unwrap();
    let hybrid = sparkplug_spec::engine::factory(proto);
    for streams in [1, 4, 8, 16] {
        for (name, host) in [("the MTP drafter", None), ("the hybrid drafter", Some(&hybrid))] {
            let engine = Steps::new(streams, host, StepCosts::default());
            let mut steps = 0;
            // The prompts and the stand-in for the MTP drafter are in it, too.
            let (ns, _) = bench(
                &format!("batch: {REQUESTS} requests, {streams} streams, {name}"),
                1,
                || (),
                |_, _| {
                    steps = black_box(replay_engine(&engine, &requests, StandIn::LIVE).unwrap()).steps;
                },
            );
            println!("    {:.0} ns per step, {:.0} per stream", ns / steps as f64, ns / (steps * streams as u64) as f64);
        }
    }
}

#[cfg(not(feature = "engine"))]
fn batches() {
    println!("batch: the engine's plan, with `--features engine`");
}

fn main() {
    println!("{:<62} {:>11} {:>11}", "ns per call", "median", "best");

    // The lookup index.
    let (records, _) = synth::records(1, 4_000, 8);
    let (quoted, prompt) = synth::quoting(2, 8_000, 400, 48, 0.02);
    let (code, _) = synth::code(3, 20_000);
    bench("lookup: push (orders 1, 2, 4)", records.len() as u64, || fresh_index(&[]), |ix, i| ix.push(records[i as usize]));
    let mut chain = [(0, 0.0f32); 7];
    let (per_token, ix) = bench(
        "lookup: push and a 7-draft query, quoted text",
        (quoted.len() - prompt) as u64,
        || fresh_index(&quoted[..prompt]),
        |ix, i| {
            ix.push(quoted[prompt + i as usize]);
            black_box(ix.draft(&mut chain));
        },
    );
    let s = ix.stats();
    println!(
        "    {:.1} % of the queries matched, {:.1} % of the pushes extended a match, {:.2} occurrences examined per query",
        100.0 * s.hits as f64 / s.queries as f64,
        100.0 * s.extended as f64 / s.pushes as f64,
        s.chain_steps as f64 / s.queries as f64
    );
    let (_, ix) = bench(
        "lookup: push and a 7-draft query, code",
        code.len() as u64,
        || fresh_index(&[]),
        |ix, i| {
            ix.push(code[i as usize]);
            black_box(ix.draft(&mut chain));
        },
    );
    let s = ix.stats();
    println!(
        "    {:.1} % of the queries matched, {:.2} occurrences examined per query",
        100.0 * s.hits as f64 / s.queries as f64,
        s.chain_steps as f64 / s.queries as f64
    );

    // The other way to find the longest match, on the part of a text it has room for. Then what a push
    // of either can cost: in a run of one token, and where a token that thousands of others followed
    // comes up in a new place.
    let automaton = |text: &[TokenId]| {
        let mut all = SuffixAutomaton::new(1 << 16, Occurrence::Newest).unwrap();
        text.iter().for_each(|&t| all.push(t).unwrap());
        all
    };
    let mut drafts = [0; 7];
    for (name, text, prompt) in [("quoted text", &quoted[..], prompt), ("code", &code[..code.len().min(1 << 16)], 0)] {
        bench(
            &format!("automaton: push and a 7-draft query, {name}"),
            (text.len() - prompt) as u64,
            || automaton(&text[..prompt]),
            |all, i| {
                all.push(text[prompt + i as usize]).unwrap();
                black_box(all.longest_match().map(|m| all.continuation(&m, &mut drafts)));
            },
        );
    }
    let run = vec![7; 8_192];
    bench("lookup: push, 8,192 tokens into a run of one token", 1, || fresh_index(&run), |ix, _| ix.push(7));
    bench("automaton: push, 8,192 tokens into a run of one token", 1, || automaton(&run), |all, _| all.push(7).unwrap());
    let fan: Vec<TokenId> = (0..10_000).flat_map(|i| [1, 2, 100 + i]).collect();
    bench("lookup: push of a token that 10,000 others followed", 1, || fresh_index(&fan), |ix, _| ix.push(2));
    bench("automaton: push of a token that 10,000 others followed", 1, || automaton(&fan), |all, _| all.push(2).unwrap());

    // The hybrid drafter takes a prompt: it looks every token up before it pushes it.
    let mut drafter = HybridDrafter::new(HybridConfig::default()).unwrap();
    for (name, text) in [("records", &records), ("code", &code), ("a document", &quoted)] {
        // A prompt of the benchmark's length, 5,633 tokens.
        let (ns, _) = bench(&format!("hybrid: begin a prompt of 5,633 tokens, {name}"), 20, || (), |_, _| drafter.begin(&text[..5_633]));
        println!("    {:.0} ns per token", ns / 5_633.0);
    }
    // What a request expects to be answered goes into the index as it is.
    let (ns, _) = bench("hybrid: take a prediction of 1,024 tokens, code", 20, || (), |_, _| drafter.predict(&code[5_633..6_657]));
    println!("    {:.0} ns per token", ns / 1_024.0);
    // The hybrid drafter's whole turn, per step.
    for shape in [Shape::Chain, Shape::Joined, Shape::Tree] {
        for (name, text, prompt) in [("quoted text", &quoted, prompt), ("records", &records, 2_000), ("code", &code, 20_000)] {
            // Every step emits at most 8 tokens: these many stay inside the text.
            let steps = ((text.len() - prompt - 8) / 8) as u64;
            let (_, t) = bench(&format!("hybrid: a step's turn, {name}, {shape:?}"), steps, || Turns::new(text, prompt, shape), |t, _| t.step());
            println!(
                "    {:.0} % of the steps ran lookup drafts, {:.2} tokens per step",
                100.0 * t.lookup_steps as f64 / steps as f64,
                t.tokens as f64 / steps as f64
            );
        }
    }
    // The dearest prediction is a wrong one: the trace looks for the text in it at every token.
    let steps = ((code.len() - 20_000 - 8) / 8) as u64;
    let wrong = || {
        let mut t = Turns::new(&code, 20_000, Shape::Chain);
        t.drafter.predict(&quoted[..1_024]);
        t
    };
    bench("hybrid: a step's turn, code, behind a wrong prediction, Chain", steps, wrong, |t, _| t.step());

    // A step of all streams of a batch.
    batches();

    // The window: seven lookup drafts, two drafts of another drafter and two alternatives, merged,
    // ranked and laid out; then the record a device reads. The index stands inside a quote.
    let mut ix = fresh_index(&quoted[..prompt]);
    let mut next = prompt;
    while ix.longest_match().is_none_or(|m| m.len < 8) {
        ix.push(quoted[next]);
        next += 1;
    }
    let root = quoted[next - 1];
    let mut builder = TreeBuilder::new(256);
    let mut tree = DraftTree::new(0);
    let (build, _) = bench(
        "tree: propose, merge, rank and lay out up to 12 drafts",
        200_000,
        || (),
        |_, i| {
            builder.begin(root);
            black_box(ix.propose(&mut builder, 7, 1 + (i % 2) as usize));
            let deepest = builder.add_chain(builder.root(), &[(root + 1, 0.6), (root + 2, 0.5)], Sources::MTP);
            builder.add_child(builder.root(), root + 3, 0.2, Sources::MTP);
            builder.add_child(deepest, root + 4, 0.3, Sources::MTP);
            black_box(builder.build_dynamic(12, 0.01, &mut tree));
        },
    );
    let mut window = SpkTreeWindow::zeroed();
    let (fill, _) = bench(
        "tree: fill the window record",
        1_000_000,
        || (),
        |_, _| {
            tree.fill_window(u64::MAX, &mut window);
            black_box(&window);
        },
    );
    println!("    the window has {} rows, {} of them after a jump", tree.rows(), tree.jumps());

    // Verification of an 8-row chain the trunk accepts whole, over candidate rows.
    let chain8 = DraftTree::chain(3, &[21, 1_021, 2_021, 3_021, 4_021, 5_021, 6_021]).unwrap();
    let state = StepState { position: 5_000, ring_base: 0, ring_entries: MAX_ROWS as u32 + 1, checkpoint_grid: 64 };
    let mut verify_ns = 0.0;
    for cands in [40usize, 512] {
        let (ids, logits, counts) = candidate_rows(8, cands, 5);
        let rows = SparseRows { ids: &ids, logits: &logits, counts: &counts, stride: cands };
        let mut verifier = Verifier::new(cands);
        let mut emitted = 0usize;
        for (label, params) in [("greedy", SamplingParams::greedy()), ("T = 0.8", SamplingParams { top_p: 0.95, ..SamplingParams::sampled(0.8, 1) })] {
            let iters = 20_000_000 / (cands as u64 * 50);
            let (ns, _) = bench(
                &format!("verify: 8-row chain, {cands} candidates per row, {label}"),
                iters,
                || (),
                |_, i| {
                    let input =
                        VerifyInput { params: SamplingParams { seed: i, ..params }, rule: Rule::Equality, stop_ids: &[2], max_emit: 8, live: u64::MAX, state };
                    emitted += verifier.verify(&chain8, &rows, &input).unwrap().n_emit();
                },
            );
            if cands == 40 && params.temperature > 0.0 {
                verify_ns = ns;
            }
            println!("    {:.2} tokens emitted per call", emitted as f64 / (7 * iters) as f64);
            emitted = 0;
        }
    }
    // The same chain under a grammar that leaves one candidate in ten.
    let (ids, mut logits, counts) = candidate_rows(8, 512, 5);
    logits.iter_mut().enumerate().filter(|(i, _)| i % 512 % 10 != 3).for_each(|(_, l)| *l = f32::NEG_INFINITY);
    let rows = SparseRows { ids: &ids, logits: &logits, counts: &counts, stride: 512 };
    let mut verifier = Verifier::new(512);
    bench(
        "verify: 8-row chain, 52 of 512 candidates unmasked, T = 0.8",
        2_000,
        || (),
        |_, i| {
            let params = SamplingParams { top_p: 0.95, ..SamplingParams::sampled(0.8, i) };
            let input = VerifyInput { params, rule: Rule::Equality, stop_ids: &[2], max_emit: 8, live: u64::MAX, state };
            black_box(verifier.verify(&chain8, &rows, &input).unwrap().n_emit());
        },
    );
    // The rejection rule over three children drawn from a declared distribution.
    let (ids, logits, counts) = candidate_rows(4, 40, 6);
    let rows = SparseRows { ids: &ids, logits: &logits, counts: &counts, stride: 40 };
    let mut verifier = Verifier::new(40);
    let mut declared = Declared { ids: [0; 8], weights: [0.0; 8], n: 0 };
    let mut top = [(0, 0.0f32); 8];
    let mut kids: [TokenId; 3] = [0; 3];
    let mut fan = DraftTree::new(3);
    bench(
        "verify: draw 3 children and reject, 40 candidates",
        200_000,
        || (),
        |_, i| {
            let n = gumbel_top_k(Row::Sparse { ids: &ids[..40], logits: &logits[..40] }, 0.8, i, 5_001, &mut top);
            for (j, &(id, w)) in top[..n].iter().enumerate() {
                (declared.ids[j], declared.weights[j]) = (id, w);
            }
            declared.n = n;
            let drawn = sample_children(&declared.ids[..n], &declared.weights[..n], &[], i, 5_001, &mut kids);
            fan.reset(3);
            for &t in &kids[..drawn] {
                fan.push(0, t, 0.3, Sources::MTP).unwrap();
            }
            let input =
                VerifyInput { params: SamplingParams::sampled(0.8, i), rule: Rule::Residual(&declared), stop_ids: &[], max_emit: 8, live: u64::MAX, state };
            black_box(verifier.verify(&fan, &rows, &input).unwrap().n_emit());
        },
    );
    // The same where the drafter declares as many tokens as the row has candidates.
    let (ids, logits, counts) = candidate_rows(4, 512, 6);
    let rows = SparseRows { ids: &ids, logits: &logits, counts: &counts, stride: 512 };
    let weights: Vec<f32> = logits[..512].iter().map(|l| (l * 0.5).exp()).collect();
    let listed = Listed(&ids[..512], &weights);
    let mut verifier = Verifier::new(512);
    bench(
        "verify: draw 3 children and reject, 512 declared",
        2_000,
        || (),
        |_, i| {
            let drawn = sample_children(listed.0, listed.1, &[], i, 5_001, &mut kids);
            fan.reset(3);
            for &t in &kids[..drawn] {
                fan.push(0, t, 0.3, Sources::MTP).unwrap();
            }
            let input =
                VerifyInput { params: SamplingParams::sampled(0.8, i), rule: Rule::Residual(&listed), stop_ids: &[], max_emit: 1, live: u64::MAX, state };
            black_box(verifier.verify(&fan, &rows, &input).unwrap().n_emit());
        },
    );

    // The co-routing planner, one latent MoE.
    let mut plan_ns = [0.0f64; 2];
    for (slot, rows) in [8usize, 16].into_iter().enumerate() {
        let logits = router_logits(rows, 7);
        let bias = vec![0.0f32; EXPERTS];
        let drafts: Vec<TokenId> = (1..rows as TokenId).collect();
        let tree = DraftTree::chain(0, &drafts).unwrap();
        let mut router = CoRouter::new(EXPERTS, TOP_K, MAX_ROWS, 16).unwrap();
        let (route, _) = bench(
            &format!("coroute: select the routes of {rows} rows (K05)"),
            2_000,
            || (),
            |_, _| router.route(black_box(&logits), &bias, &RouterConfig::NEMOCHONK, rows).unwrap(),
        );
        let (exact, _) = bench(
            &format!("coroute: plan {rows} rows, every route"),
            20_000,
            || (),
            |_, _| {
                black_box(router.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap().union_experts);
            },
        );
        let budget = router.report().union_experts as usize * 3 / 4;
        bench(
            &format!("coroute: plan {rows} rows under a budget of {budget} routed experts"),
            20_000,
            || (),
            |_, _| {
                black_box(router.plan(&tree, u64::MAX, CoRoutePolicy::DropRows { max_experts: budget }, 0, ExpertFormat::W25).unwrap().live_rows);
            },
        );
        let dropped = router.report().dropped_rows;
        router.plan(&tree, u64::MAX, CoRoutePolicy::Exact, 0, ExpertFormat::W25).unwrap();
        let mut groups = vec![0u8; router.groups_bytes()];
        let (write, _) = bench(
            &format!("coroute: write the Groups record of {rows} rows"),
            20_000,
            || (),
            |_, _| {
                black_box(router.write_groups(&mut groups).unwrap());
            },
        );
        let r = router.report();
        println!(
            "    {} routes to {} distinct routed experts: {:.1} MB streamed, {:.1} MB saved by sharing; the budget drops {dropped} rows",
            r.routes,
            r.union_experts,
            r.expert_bytes as f64 / 1e6,
            r.saved_bytes as f64 / 1e6
        );
        plan_ns[slot] = route + exact + write;
    }

    // What the host adds to a step: the index, the window and the verification are its own. The
    // planner is the reference of a device kernel and is listed for scale.
    let host = per_token * 2.5 + build + fill + verify_ns;
    println!();
    println!("host side of a step (push 2.5 tokens with their queries, build, record, verify): {:.2} µs", host / 1e3);
    println!(
        "planner reference over {BLOCKS} latent MoE: {:.1} µs at 8 rows, {:.1} µs at 16 rows",
        plan_ns[0] * BLOCKS as f64 / 1e3,
        plan_ns[1] * BLOCKS as f64 / 1e3
    );
}

//! The hybrid drafter decides how many tokens a step emits and nothing else (docs/V2_SPEC_TREE.md
//! §7.4), at temperature 0 and above it.
//!
//! A toy trunk gives every context a fixed distribution; a toy MTP drafter, the same one disturbed,
//! drafts its most probable tokens. Whatever windows the drafter fills, from either source:
//!
//! - under the equality rule (K14's, the engine's) the sequence *is* the K = 0 sequence, windows that
//!   branch included, and whatever the request predicted;
//! - under rejection sampling the joint distribution of the first tokens is the trunk's (χ² and
//!   total variation), and a draft is accepted as often as under equality, with the trunk's own
//!   probability of the token — its drafts are functions of the context, not draws;
//! - a rule that accepts likely drafts outright, on the same drafts, fails the same test.
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::stats::fit;
use sparkplug_spec::tree::DraftTree;
use sparkplug_spec::verify::{DenseRows, DraftDists, Draw, Row, Rule, SamplingParams, StepState, Verifier, VerifyInput};
use sparkplug_spec::{HybridConfig, HybridDrafter, LookupConfig, MtpDrafts, Shape, TokenId, MAX_ROWS};

const V: usize = 5;
/// The trunk depends on the last two tokens and on the position modulo this, so that a greedy
/// sequence is not a short cycle.
const PHASES: usize = 9;

struct World {
    trunk: Vec<[f32; V]>,
    mtp: Vec<[f32; V]>,
}

impl World {
    fn new(seed: u64) -> Self {
        let mut rng = SplitMix64(seed);
        let trunk: Vec<[f32; V]> = (0..V * V * PHASES).map(|_| std::array::from_fn(|_| (rng.normal() * 1.4) as f32)).collect();
        let mtp = trunk.iter().map(|p| std::array::from_fn(|i| p[i] + (rng.normal() * 0.5) as f32)).collect();
        World { trunk, mtp }
    }

    fn at(ctx: &[TokenId]) -> usize {
        (ctx[ctx.len() - 2] as usize * V + ctx[ctx.len() - 1] as usize) * PHASES + ctx.len() % PHASES
    }

    /// The `n` tokens the MTP drafter makes of a context: its most probable one, then on from it.
    fn mtp_drafts(&self, ctx: &[TokenId], n: usize) -> Vec<TokenId> {
        let mut c = ctx.to_vec();
        for _ in 0..n {
            let q = &self.mtp[Self::at(&c)];
            c.push((0..V).fold(0, |b, i| if q[i] > q[b] { i } else { b }) as TokenId);
        }
        c.split_off(ctx.len())
    }
}

/// Every draft is a function of the context before it.
struct Fixed;

impl DraftDists for Fixed {
    fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Accept {
    Equality,
    Rejection,
    /// Not a rule: accepts a draft the trunk finds likely.
    Likely,
}

/// What the windows of a run held, and what became of them.
#[derive(Debug, Default, Clone, Copy)]
struct Seen {
    lookup_windows: u64,
    lookup_accepted: u64,
    mtp_windows: u64,
    mtp_accepted: u64,
    on_demand: u64,
    deepest: usize,
    /// Windows with more than one path, and those of which a branch was accepted.
    branched: u64,
    rescued: u64,
    /// First lookup drafts, and the sum of the probabilities the trunk gave them.
    first: u64,
    first_accepted: u64,
    first_probability: f64,
}

struct Decoder<'a> {
    world: &'a World,
    drafter: HybridDrafter,
    verifier: Verifier,
    accept: Accept,
    with_mtp: bool,
    seen: Seen,
}

impl<'a> Decoder<'a> {
    fn new(world: &'a World, accept: Accept, with_mtp: bool) -> Self {
        Decoder::with(world, accept, with_mtp, Shape::Chain)
    }

    fn with(world: &'a World, accept: Accept, with_mtp: bool, shape: Shape) -> Self {
        let lookup = LookupConfig { capacity: 1 << 11, ..Default::default() };
        let drafter = HybridDrafter::new(HybridConfig { lookup, shape, ..Default::default() }).unwrap();
        Decoder { world, drafter, verifier: Verifier::new(V), accept, with_mtp, seen: Seen::default() }
    }

    /// The trunk's probability of `token` after `ctx`, as the sampler draws it.
    fn probability(&mut self, ctx: &[TokenId], params: &SamplingParams, token: TokenId) -> f64 {
        let (mut ids, mut probs) = ([0; V], [0.0; V]);
        let n = self.verifier.kept_distribution(Row::Dense(&self.world.trunk[World::at(ctx)]), params, &mut ids, &mut probs).unwrap();
        ids[..n].iter().position(|&i| i == token).map_or(0.0, |i| probs[i])
    }

    /// Decodes `n` tokens after `prompt`, window by window as an engine does.
    fn decode(&mut self, prompt: &[TokenId], n: usize, params: &SamplingParams) -> Vec<TokenId> {
        self.decode_predicted(prompt, &[], n, params)
    }

    /// [`decode`](Self::decode) of a request that expects `prediction`.
    fn decode_predicted(&mut self, prompt: &[TokenId], prediction: &[TokenId], n: usize, params: &SamplingParams) -> Vec<TokenId> {
        self.drafter.begin(prompt);
        self.drafter.predict(prediction);
        let mut ctx = prompt.to_vec();
        let mut mtp: Vec<TokenId> = vec![];
        let mut tree = DraftTree::new(0);
        while ctx.len() < prompt.len() + n {
            let left = prompt.len() + n - ctx.len();
            mtp.truncate(left - 1);
            let (room, most) = (7.min(left - 1), 2.min(left.saturating_sub(2)));
            let beside = self.with_mtp.then_some(MtpDrafts { tokens: &mtp, most });
            let k = if self.drafter.config().shape == Shape::Tree {
                self.drafter.propose_tree(beside, room, &mut tree)
            } else {
                let mut out = [0; 7];
                let k = self.drafter.propose_chain(beside, &mut out[..room]);
                tree = DraftTree::chain(ctx[ctx.len() - 1], &out[..k]).unwrap();
                k
            };
            if k == 0 {
                tree = DraftTree::chain(ctx[ctx.len() - 1], &std::mem::take(&mut mtp)).unwrap();
            }
            if k > 0 {
                self.seen.first += 1;
                self.seen.first_probability += self.probability(&ctx, params, tree.token(1));
            }
            let emitted = self.step(&ctx, &tree, left, params);
            let accepted = emitted.len() - 1;
            if k > 0 {
                self.seen.lookup_windows += 1;
                self.seen.lookup_accepted += accepted as u64;
                self.seen.first_accepted += (accepted > 0) as u64;
                self.seen.deepest = self.seen.deepest.max(accepted);
                self.seen.branched += (tree.jumps() > 0) as u64;
                self.seen.rescued += (accepted > 0 && tree.token(1) != emitted[0]) as u64;
            } else if tree.drafts() > 0 {
                self.seen.mtp_windows += 1;
                self.seen.mtp_accepted += accepted as u64;
                self.drafter.observe_mtp(accepted, accepted < tree.drafts());
            }
            self.drafter.extend(&emitted);
            ctx.extend(&emitted);
            if self.with_mtp {
                let most = 2.min((prompt.len() + n).saturating_sub(ctx.len() + 1));
                let made = if k > 0 { self.drafter.mtp_on_demand(most) } else { self.drafter.mtp_drafts(most) };
                self.seen.on_demand += (k > 0 && made > 0) as u64;
                mtp = self.world.mtp_drafts(&ctx, made);
            }
        }
        ctx.split_off(prompt.len())
    }

    /// The tokens a window emits after `ctx`, whose last token is its row 0.
    fn step(&mut self, ctx: &[TokenId], tree: &DraftTree, left: usize, params: &SamplingParams) -> Vec<TokenId> {
        let mut spelled = ctx.to_vec();
        if self.accept == Accept::Likely {
            for &d in &tree.tokens()[1..] {
                if self.probability(&spelled, params, d) < 0.4 {
                    break;
                }
                spelled.push(d);
            }
            let row = Row::Dense(&self.world.trunk[World::at(&spelled)]);
            spelled.push(self.verifier.sample_row(row, params, spelled.len() as u64).unwrap());
            return spelled.split_off(ctx.len());
        }
        // A row's logits are those of the tokens on its path.
        let mut data = vec![];
        for row in 0..tree.rows() {
            let mut path = [0; MAX_ROWS];
            let n = tree.path(row, &mut path);
            spelled.truncate(ctx.len());
            spelled.extend(path[1..n].iter().map(|&r| tree.token(r as usize)));
            data.extend(self.world.trunk[World::at(&spelled)]);
        }
        let input = VerifyInput {
            params: *params,
            rule: if self.accept == Accept::Equality { Rule::Equality } else { Rule::Residual(&Fixed) },
            stop_ids: &[],
            max_emit: left,
            live: tree.all_rows(),
            state: StepState { position: ctx.len() as u64 - 1, ring_base: 0, ring_entries: 9, checkpoint_grid: 64 },
        };
        self.verifier.verify(tree, &DenseRows { data: &data, vocab: V }, &input).unwrap().emitted().to_vec()
    }
}

/// The sequence K = 0 emits: one token per step, each sampled at its position.
fn plain(world: &World, prompt: &[TokenId], n: usize, params: &SamplingParams) -> Vec<TokenId> {
    let (mut ctx, mut v) = (prompt.to_vec(), Verifier::new(V));
    for _ in 0..n {
        let t = v.sample_row(Row::Dense(&world.trunk[World::at(&ctx)]), params, ctx.len() as u64).unwrap();
        ctx.push(t);
    }
    ctx.split_off(prompt.len())
}

/// A prompt that repeats itself, so that its suffix has been seen before.
const PROMPT: [TokenId; 14] = [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 1, 2, 3];

/// The answer as somebody might expect it: one token in eight is another, or is missing.
fn disturbed(answer: &[TokenId], seed: u64) -> Vec<TokenId> {
    let mut rng = SplitMix64(seed);
    let mut token = |t: TokenId| match rng.below(16) {
        0 => Some(rng.below(V as u64) as TokenId),
        1 => None,
        _ => Some(t),
    };
    answer.iter().filter_map(|&t| token(t)).collect()
}

/// A prediction changes how many steps an answer takes, and no token of it.
#[test]
fn whatever_is_predicted_the_k0_sequence_is_emitted() {
    const N: usize = 300;
    // Windows without a prediction, with the answer itself, with one disturbed and with one of random tokens.
    let mut windows = [0; 4];
    for seed in 1..=4u64 {
        let world = World::new(seed);
        let mut rng = SplitMix64(seed ^ 0x77);
        let random: Vec<TokenId> = (0..N).map(|_| rng.below(V as u64) as TokenId).collect();
        for temperature in [0.0, 0.7, 1.3] {
            let params = SamplingParams { temperature, seed, ..Default::default() };
            let want = plain(&world, &PROMPT, N, &params);
            let predictions = [vec![], want.clone(), disturbed(&want, seed), random.clone()];
            for (with_mtp, shape) in [(false, Shape::Chain), (true, Shape::Chain), (true, Shape::Joined), (true, Shape::Tree)] {
                for (prediction, windows) in predictions.iter().zip(&mut windows) {
                    let mut d = Decoder::with(&world, Accept::Equality, with_mtp, shape);
                    let at = format!("seed {seed}, {params:?}, MTP {with_mtp}, {shape:?}");
                    assert_eq!(d.decode_predicted(&PROMPT, prediction, N, &params), want, "{at}");
                    *windows += N as u64 - d.seen.lookup_accepted - d.seen.mtp_accepted;
                    let came = d.drafter.copies().trace().predicted();
                    assert_eq!(came.accepted + came.rejected, prediction.len() as u64, "{at}");
                }
            }
        }
    }
    let [none, right, nearly, wrong] = windows.map(|w| w as f64 / (4 * 3 * 4) as f64);
    assert_eq!(right, 38.0, "every window but the last emits 8 tokens of {N}");
    assert!(nearly < 0.75 * none && wrong < 1.05 * none, "{none} windows without a prediction, {nearly} with most of it right, {wrong} with none");
}

#[test]
fn its_windows_emit_the_k0_sequence() {
    let mut total = Seen::default();
    for seed in 1..=6u64 {
        let world = World::new(seed);
        for (temperature, top_k, top_p, min_p) in [(0.0, 0, 1.0, 0.0), (0.35, 0, 1.0, 0.0), (0.7, 0, 0.9, 0.0), (1.3, 4, 0.95, 0.05)] {
            for draw in [Draw::InverseCdf, Draw::GumbelMax] {
                let params = SamplingParams { temperature, top_k, top_p, min_p, seed, draw };
                let want = plain(&world, &PROMPT, 400, &params);
                for (with_mtp, shape) in [(false, Shape::Chain), (true, Shape::Chain), (true, Shape::Joined), (false, Shape::Tree), (true, Shape::Tree)] {
                    let mut d = Decoder::with(&world, Accept::Equality, with_mtp, shape);
                    // A second request on the same drafter: what it learned moves windows, not tokens.
                    for _ in 0..2 {
                        assert_eq!(d.decode(&PROMPT, 400, &params), want, "seed {seed}, {params:?}, MTP {with_mtp}, {shape:?}");
                    }
                    assert!(d.seen.lookup_windows > 0, "seed {seed}, {params:?}, MTP {with_mtp}, {shape:?}: {:?}", d.seen);
                    assert!(shape == Shape::Tree || d.seen.branched == 0, "{shape:?}: {:?}", d.seen);
                    total.lookup_accepted += d.seen.lookup_accepted;
                    total.mtp_accepted += d.seen.mtp_accepted;
                    total.on_demand += d.seen.on_demand;
                    total.deepest = total.deepest.max(d.seen.deepest);
                    total.branched += d.seen.branched;
                    total.rescued += d.seen.rescued;
                }
            }
        }
    }
    assert!(total.lookup_accepted > 5_000 && total.mtp_accepted > 5_000 && total.on_demand > 500 && total.deepest == 7, "{total:?}");
    assert!(total.branched > 5_000 && total.rescued > 1_000, "{total:?}");
}

/// The joint distribution of the first three tokens after the prompt: cell `x₀ + 5·x₁ + 25·x₂`.
fn joint(world: &World, params: &SamplingParams) -> Vec<f64> {
    let mut d = Decoder::new(world, Accept::Equality, false);
    (0..V * V * V)
        .map(|cell| {
            let mut ctx = PROMPT.to_vec();
            [cell % V, cell / V % V, cell / V / V].iter().fold(1.0, |p, &x| {
                let q = d.probability(&ctx, params, x as TokenId);
                ctx.push(x as TokenId);
                p * q
            })
        })
        .collect()
}

#[test]
fn rejection_sampling_of_its_drafts_is_exact() {
    let world = World::new(3);
    let trials = 120_000u64;
    for (temperature, top_k, top_p, min_p) in [(1.0, 0, 1.0, 0.0), (0.7, 0, 0.9, 0.0), (1.3, 4, 0.95, 0.05)] {
        let base = SamplingParams { temperature, top_k, top_p, min_p, ..Default::default() };
        let want = joint(&world, &base);
        assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        for with_mtp in [false, true] {
            let run = |accept| {
                let mut d = Decoder::new(&world, accept, with_mtp);
                let mut counts = vec![0u64; V * V * V];
                for t in 0..trials {
                    let params = SamplingParams { seed: t.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51, ..base };
                    let x = d.decode(&PROMPT, 3, &params);
                    counts[x[0] as usize + V * x[1] as usize + V * V * x[2] as usize] += 1;
                }
                (fit(&counts, &want, 5.0), d.seen)
            };
            for accept in [Accept::Rejection, Accept::Equality] {
                let (f, seen) = run(accept);
                let at = format!("{accept:?}, {base:?}, MTP {with_mtp}: {f:?}, {seen:?}");
                assert!(f.p > 1e-4 && f.tv < 0.02, "{at}");
                assert!(seen.first + seen.mtp_windows > trials / 8 && seen.first > 1_000, "{at}: the drafts are there to be verified");
                // Both rules accept a draft with the trunk's probability of its token.
                let (n, p) = (seen.first as f64, seen.first_probability / seen.first as f64);
                let rate = seen.first_accepted as f64 / n;
                assert!((rate - p).abs() < 5.0 * (p * (1.0 - p) / n).sqrt() + 1e-9, "{at}: accepted {rate}, probability {p}");
            }
        }
    }
    // The test sees a rule that is wrong: the same drafts, taken outright where they are likely.
    let base = SamplingParams { temperature: 1.0, ..Default::default() };
    let mut d = Decoder::new(&world, Accept::Likely, true);
    let mut counts = vec![0u64; V * V * V];
    for t in 0..trials {
        let x = d.decode(&PROMPT, 3, &SamplingParams { seed: t.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51, ..base });
        counts[x[0] as usize + V * x[1] as usize + V * V * x[2] as usize] += 1;
    }
    let f = fit(&counts, &joint(&world, &base), 5.0);
    assert!(f.p < 1e-9 && f.tv > 0.03, "{f:?}");
}

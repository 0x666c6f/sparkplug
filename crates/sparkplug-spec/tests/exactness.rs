//! Verification emits the trunk's distribution (docs/V2_SPEC_TREE.md §5).
//!
//! A toy trunk gives every context a fixed distribution over five tokens; a toy drafter gives it
//! another. Four kinds of evidence:
//!
//! - under the equality rule the emitted sequence *is* the K = 0 sequence, token for token, for
//!   any tree, any set of dropped rows and both draws;
//! - under the rejection rule the joint distribution of the first three emitted tokens fits the
//!   trunk's (χ² and total variation), for sampled, deterministic and mixed children;
//! - at every temperature and whatever a drafter declares, neither rule emits a token the trunk
//!   rules out;
//! - the same tests reject two rules that are subtly wrong, so a pass means something.
use sparkplug_spec::rng::{uniform53, SplitMix64, STREAM_ACCEPT, STREAM_RESIDUAL};
use sparkplug_spec::stats::fit;
use sparkplug_spec::tree::{DraftTree, Sources};
use sparkplug_spec::verify::{
    gumbel_top_k, sample_children, DenseRows, DraftDists, Draw, Row, Rule, SamplingParams, SparseRows, StepState, Verifier, VerifyInput,
};
use sparkplug_spec::{SpecError, TokenId, MAX_ROWS};

const V: usize = 5;
const IDS: [TokenId; V] = [0, 1, 2, 3, 4];
const START: [TokenId; 2] = [3, 1];
/// Position of the token before the first emitted one: any constant, the same in every run.
const BASE: u64 = 1_000;

/// Logits after a context, a fixed function of its last two tokens.
struct Toy {
    trunk: Vec<[f32; V]>,
    drafter: Vec<[f32; V]>,
}

impl Toy {
    fn new() -> Self {
        let mut rng = SplitMix64(0xA11CE);
        let trunk: Vec<[f32; V]> = (0..V * V).map(|_| std::array::from_fn(|_| (rng.normal() * 1.3) as f32)).collect();
        // The drafter is the trunk, disturbed: close enough to be accepted often, never equal.
        let drafter = trunk.iter().map(|p| std::array::from_fn(|i| p[i] + (rng.normal() * 0.6) as f32)).collect();
        Toy { trunk, drafter }
    }
    fn at(ctx: &[TokenId]) -> usize {
        ctx[ctx.len() - 2] as usize * V + ctx[ctx.len() - 1] as usize
    }
    fn trunk(&self, ctx: &[TokenId]) -> &[f32; V] {
        &self.trunk[Self::at(ctx)]
    }
    fn drafter(&self, ctx: &[TokenId]) -> &[f32; V] {
        &self.drafter[Self::at(ctx)]
    }
}

/// The distribution a K = 0 step samples from, the slow and obvious way: probability per token id.
/// As K14 defines it: `min_p` keeps the tokens of weight `exp((logit − best) ÷ T) ≥ min_p`, `top_k`
/// the first k of those, and `top_p` the shortest prefix whose share of the weight still kept
/// reaches `top_p`.
fn kept(logits: &[f32; V], p: &SamplingParams) -> [f64; V] {
    let mut order: Vec<usize> = (0..V).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let mut out = [0.0; V];
    if p.temperature == 0.0 {
        out[order[0]] = 1.0;
        return out;
    }
    // K14's rule (`sparkplug_core::sampler::{kept_candidates, draw}`), written out independently.
    let w: Vec<f64> = order.iter().map(|&i| ((logits[i] as f64 - logits[order[0]] as f64) / p.temperature as f64).exp()).collect();
    let mut keep = V;
    if p.min_p > 0.0 {
        keep = keep.min(w.iter().take_while(|&&x| x >= p.min_p as f64).count().max(1));
    }
    if p.top_k > 0 {
        keep = keep.min(p.top_k as usize);
    }
    if p.top_p < 1.0 {
        let bound = p.top_p as f64 * w[..keep].iter().sum::<f64>();
        let mut cum = 0.0;
        let mut n = 0;
        for &x in &w[..keep] {
            n += 1;
            cum += x;
            if cum >= bound {
                break;
            }
        }
        keep = n;
    }
    let z: f64 = w[..keep].iter().sum();
    for i in 0..keep {
        out[order[i]] = w[i] / z;
    }
    out
}

fn softmax(logits: &[f32; V], temperature: f32) -> [f32; V] {
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let w: [f32; V] = std::array::from_fn(|i| ((logits[i] - m) / temperature).exp());
    let z: f32 = w.iter().sum();
    w.map(|x| x / z)
}

/// The joint distribution of the first `len` tokens after `START`: cell `x₀ + 5·x₁ + 25·x₂ …`.
fn joint(toy: &Toy, p: &SamplingParams, len: usize) -> Vec<f64> {
    let mut out = vec![0.0; V.pow(len as u32)];
    for (cell, prob) in out.iter_mut().enumerate() {
        let mut ctx = START.to_vec();
        *prob = 1.0;
        let mut c = cell;
        for _ in 0..len {
            let x = c % V;
            c /= V;
            *prob *= kept(toy.trunk(&ctx), p)[x];
            ctx.push(x as TokenId);
        }
    }
    out
}

/// How the drafts of a step are made.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Drafts {
    /// K = 0.
    None,
    /// `widths[d]` children drawn without replacement from the drafter's distribution under every row of depth `d`.
    Sampled(&'static [usize]),
    /// Under every row of the first two depths: the drafter's most probable token, then `n` draws without it.
    Hybrid(usize),
    /// The drafter's `n` most probable tokens under the root and under its first child, declared deterministic.
    Top(usize),
    /// The same children, wrongly declared as draws from the drafter's distribution.
    TopDeclaredSampled(usize),
    /// A chain of `n` drafts, each the most perturbed token of the drafter with the sampler's noise.
    Coupled(usize),
    /// One child drawn from the drafter's distribution with variates of its own.
    Independent,
}

/// What the drafter declares about the rows of one step.
#[derive(Default)]
struct Dists {
    weights: Vec<[f32; V]>,
    declared: Vec<bool>,
    deterministic: Vec<usize>,
}

impl DraftDists for Dists {
    fn dist(&self, row: usize) -> Option<(&[TokenId], &[f32])> {
        self.declared[row].then(|| (&IDS[..], &self.weights[row][..]))
    }
    fn deterministic(&self, row: usize) -> usize {
        self.deterministic[row]
    }
}

/// One generation: the toy trunk, a drafter and a verifier, step after step.
struct Run<'a> {
    toy: &'a Toy,
    params: SamplingParams,
    residual: bool,
    drafts: Drafts,
    /// Rows dropped in every step, as a planner under a budget would.
    dead: u64,
    /// The most tokens one step may emit, and the most steps a generation takes.
    step_cap: usize,
    max_steps: usize,
    stop: Option<TokenId>,
    verifier: Verifier,
    tree: DraftTree,
    dists: Dists,
    ctx_of: Vec<Vec<TokenId>>,
    data: Vec<f32>,
    /// Drafts verified and accepted at the root over the run.
    root_children: u64,
    root_accepted: u64,
}

impl<'a> Run<'a> {
    fn new(toy: &'a Toy, params: SamplingParams, residual: bool, drafts: Drafts) -> Self {
        Run {
            toy,
            params,
            residual,
            drafts,
            dead: 0,
            step_cap: MAX_ROWS,
            max_steps: usize::MAX,
            stop: None,
            verifier: Verifier::new(V),
            tree: DraftTree::new(0),
            dists: Dists::default(),
            ctx_of: vec![],
            data: vec![],
            root_children: 0,
            root_accepted: 0,
        }
    }

    fn top(&self, ctx: &[TokenId], n: usize) -> Vec<TokenId> {
        let q = self.toy.drafter(ctx);
        let mut order: Vec<usize> = (0..V).collect();
        order.sort_by(|&a, &b| q[b].partial_cmp(&q[a]).unwrap().then(a.cmp(&b)));
        order[..n].iter().map(|&i| i as TokenId).collect()
    }

    /// Adds the children of `row` and, depth first, theirs.
    fn grow(&mut self, row: usize, position: u64) {
        let depth = self.tree.depth(row);
        let ctx = self.ctx_of[row].clone();
        let t = if self.params.temperature > 0.0 { self.params.temperature } else { 1.0 };
        let q = softmax(self.toy.drafter(&ctx), t);
        self.dists.weights[row] = q;
        let child_position = position + depth as u64 + 1;
        let mut drawn = [0; V];
        let children: Vec<TokenId> = match self.drafts {
            Drafts::None => vec![],
            Drafts::Sampled(widths) if depth < widths.len() => {
                self.dists.declared[row] = true;
                let n = sample_children(&IDS, &q, &[], self.params.seed, child_position, &mut drawn[..widths[depth]]);
                drawn[..n].to_vec()
            }
            Drafts::Hybrid(n) if depth < 2 => {
                self.dists.declared[row] = true;
                self.dists.deterministic[row] = 1;
                let first = self.top(&ctx, 1);
                let n = sample_children(&IDS, &q, &first, self.params.seed, child_position, &mut drawn[..n]);
                first.into_iter().chain(drawn[..n].iter().copied()).collect()
            }
            Drafts::Top(n) if depth == 0 || (depth == 1 && self.tree.rank(row) == 0) => self.top(&ctx, n),
            Drafts::TopDeclaredSampled(n) if depth == 0 => {
                self.dists.declared[row] = true;
                self.top(&ctx, n)
            }
            Drafts::Coupled(n) if depth < n => {
                let mut best = [(0, 0.0); 1];
                gumbel_top_k(Row::Dense(self.toy.drafter(&ctx)), self.params.temperature, self.params.seed, child_position, &mut best);
                vec![best[0].0]
            }
            Drafts::Independent if depth == 0 => {
                // A seed of the drafter's own: nothing ties the draft to the sampler's variate.
                let n = sample_children(&IDS, &q, &[], self.params.seed ^ 0x5EED_D4AF, child_position, &mut drawn[..1]);
                drawn[..n].to_vec()
            }
            _ => vec![],
        };
        for token in children {
            let child = self.tree.push(row, token, 0.5, Sources::MTP).unwrap();
            let mut c = ctx.clone();
            c.push(token);
            self.ctx_of.push(c);
            self.dists.weights.push([0.0; V]);
            self.dists.declared.push(false);
            self.dists.deterministic.push(0);
            self.grow(child, position);
        }
    }

    /// Decodes `len` tokens after `START` (fewer if the stop token comes first).
    fn decode(&mut self, len: usize) -> Vec<TokenId> {
        let mut ctx = START.to_vec();
        let mut out: Vec<TokenId> = vec![];
        let mut steps = 0;
        while out.len() < len && steps < self.max_steps {
            steps += 1;
            let position = BASE + out.len() as u64;
            self.tree.reset(*ctx.last().unwrap());
            self.ctx_of.clear();
            self.ctx_of.push(ctx.clone());
            self.dists = Dists { weights: vec![[0.0; V]], declared: vec![false], deterministic: vec![0] };
            self.grow(0, position);
            // The trunk's rows: each computed from the context its path spells. A dropped row is
            // not computed: it holds NaN, which the verifier would refuse if it read it.
            self.data.clear();
            for r in 0..self.tree.rows() {
                let live = r == 0 || self.dead >> r & 1 == 0;
                self.data.extend(if live { *self.toy.trunk(&self.ctx_of[r]) } else { [f32::NAN; V] });
            }
            let stop = self.stop.map(|s| [s]);
            let input = VerifyInput {
                params: self.params,
                rule: if self.residual { Rule::Residual(&self.dists) } else { Rule::Equality },
                stop_ids: stop.as_ref().map_or(&[][..], |s| &s[..]),
                max_emit: self.step_cap.min(len - out.len()),
                live: !self.dead,
                state: StepState { position, ring_base: 0, ring_entries: MAX_ROWS as u32 + 1, checkpoint_grid: 64 },
            };
            let outcome = self.verifier.verify(&self.tree, &DenseRows { data: &self.data, vocab: V }, &input).unwrap();
            assert_eq!(outcome.rollback.position, position + outcome.n_emit() as u64);
            assert_eq!(outcome.path().len(), outcome.n_emit());
            self.root_children += (self.tree.children(0).count() > 0) as u64;
            self.root_accepted += (outcome.accepted() > 0) as u64;
            out.extend(outcome.emitted());
            ctx.extend(outcome.emitted());
            if outcome.stop_hit {
                break;
            }
        }
        out
    }
}

fn cell(tokens: &[TokenId]) -> usize {
    tokens.iter().rev().fold(0, |c, &t| c * V + t as usize)
}

const PLAIN: SamplingParams = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0, draw: Draw::InverseCdf };
const NUCLEUS: SamplingParams = SamplingParams { temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0, seed: 0, draw: Draw::InverseCdf };
const TRUNCATED: SamplingParams = SamplingParams { temperature: 1.3, top_k: 4, top_p: 0.95, min_p: 0.05, seed: 0, draw: Draw::InverseCdf };

/// Emits `trials` sequences of three tokens and counts them by cell.
fn histogram(toy: &Toy, params: SamplingParams, residual: bool, drafts: Drafts, trials: u64, tune: impl Fn(&mut Run<'_>, u64)) -> (Vec<u64>, u64, u64) {
    let mut counts = vec![0u64; V * V * V];
    let mut run = Run::new(toy, params, residual, drafts);
    for seed in 0..trials {
        run.params.seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51;
        tune(&mut run, seed);
        counts[cell(&run.decode(3))] += 1;
    }
    (counts, run.root_accepted, run.root_children)
}

fn first_token(counts: &[u64]) -> [u64; V] {
    std::array::from_fn(|x| counts.iter().enumerate().filter(|(c, _)| c % V == x).map(|(_, &n)| n).sum())
}

fn first_token_probs(probs: &[f64]) -> [f64; V] {
    std::array::from_fn(|x| probs.iter().enumerate().filter(|(c, _)| c % V == x).map(|(_, &p)| p).sum())
}

#[test]
fn the_sampler_draws_from_the_kept_distribution() {
    let toy = Toy::new();
    for draw in [Draw::InverseCdf, Draw::GumbelMax] {
        for base in [PLAIN, NUCLEUS, TRUNCATED] {
            let params = SamplingParams { draw, ..base };
            let want = joint(&toy, &params, 3);
            let (counts, _, _) = histogram(&toy, params, false, Drafts::None, 150_000, |_, _| {});
            let f = fit(&counts, &want, 5.0);
            assert!(f.p > 1e-4 && f.tv < 0.02, "{draw:?} {base:?}: {f:?}");
            let f1 = fit(&first_token(&counts), &first_token_probs(&want), 5.0);
            assert!(f1.p > 1e-4 && f1.tv < 0.006, "{draw:?} {base:?}, first token: {f1:?}");
        }
    }
    // Truncation is real: the nucleus drops tokens the plain distribution has.
    assert!(joint(&toy, &NUCLEUS, 1).iter().filter(|&&p| p == 0.0).count() >= 1 && joint(&toy, &PLAIN, 1).iter().all(|&p| p > 0.0));
}

#[test]
fn equality_emits_the_k0_sequence_whatever_the_tree() {
    let toy = Toy::new();
    let mut rng = SplitMix64(42);
    let mut accepted = 0u64;
    for trial in 0..1_500u64 {
        let draw = if trial % 2 == 0 { Draw::InverseCdf } else { Draw::GumbelMax };
        let base = [PLAIN, NUCLEUS, TRUNCATED, SamplingParams::greedy()][(trial % 4) as usize];
        let params = SamplingParams { seed: rng.next_u64(), draw, ..base };
        let k0 = Run::new(&toy, params, false, Drafts::None).decode(20);
        for drafts in [Drafts::Sampled(&[2, 2, 1]), Drafts::Hybrid(2), Drafts::Top(3), Drafts::Coupled(6), Drafts::Independent] {
            let mut run = Run::new(&toy, params, false, drafts);
            // Any rows dropped, any cap on the tokens of a step: the sequence does not move.
            run.dead = rng.next_u64() & rng.next_u64();
            run.step_cap = 1 + rng.below(6) as usize;
            assert_eq!(run.decode(20), k0, "trial {trial}, {drafts:?}, dead {:#x}", run.dead);
            accepted += run.root_accepted;
        }
        // A stop token ends both runs at the same place.
        let stop = k0[10];
        let mut run = Run::new(&toy, params, false, Drafts::Hybrid(2));
        run.stop = Some(stop);
        let cut = k0.iter().position(|&t| t == stop).unwrap();
        assert_eq!(run.decode(20), k0[..=cut]);
    }
    assert!(accepted > 20_000, "the trees were not idle: {accepted} steps accepted a draft");
}

#[test]
fn greedy_verification_is_exact_under_both_rules() {
    let toy = Toy::new();
    let k0 = Run::new(&toy, SamplingParams::greedy(), false, Drafts::None).decode(40);
    for residual in [false, true] {
        for drafts in [Drafts::Sampled(&[3, 2]), Drafts::Hybrid(1), Drafts::Top(2), Drafts::Coupled(7)] {
            let mut run = Run::new(&toy, SamplingParams::greedy(), residual, drafts);
            assert_eq!(run.decode(40), k0, "{drafts:?}, rejection rule: {residual}");
            assert!(run.root_accepted > 0);
        }
    }
    // Greedy means the largest logit.
    let mut ctx = START.to_vec();
    for &t in &k0 {
        let p = toy.trunk(&ctx);
        assert!(p.iter().all(|&l| l <= p[t as usize]));
        ctx.push(t);
    }
}

#[test]
fn rejection_preserves_the_joint_distribution() {
    let toy = Toy::new();
    let scenarios: [(Drafts, SamplingParams); 6] = [
        (Drafts::Sampled(&[2, 2]), PLAIN),
        (Drafts::Sampled(&[3, 1, 1]), NUCLEUS),
        (Drafts::Sampled(&[1, 1, 1]), TRUNCATED),
        (Drafts::Hybrid(2), PLAIN),
        (Drafts::Hybrid(1), TRUNCATED),
        (Drafts::Top(2), NUCLEUS),
    ];
    for (drafts, params) in scenarios {
        let want = joint(&toy, &params, 3);
        let (counts, accepted, verified) = histogram(&toy, params, true, drafts, 150_000, |_, _| {});
        let f = fit(&counts, &want, 5.0);
        assert!(f.p > 1e-4 && f.tv < 0.02, "{drafts:?} {params:?}: {f:?}");
        let f1 = fit(&first_token(&counts), &first_token_probs(&want), 5.0);
        assert!(f1.p > 1e-4 && f1.tv < 0.006, "{drafts:?} {params:?}, first token: {f1:?}");
        // (The last step of a trial may emit a single token and so accepts nothing.)
        assert!(accepted * 4 > verified, "{drafts:?}: only {accepted} of {verified} steps accepted a draft");
    }
    // Rows dropped by a budget and steps cut short by the token budget change nothing: both
    // depend on the trial, never on the tokens drawn.
    let want = joint(&toy, &PLAIN, 3);
    let (counts, _, _) = histogram(&toy, PLAIN, true, Drafts::Sampled(&[2, 2]), 150_000, |run, seed| {
        run.dead = [0, 0b10, 0b1000, 0b10100][(seed % 4) as usize];
        run.step_cap = 1 + (seed % 3) as usize;
    });
    let f = fit(&counts, &want, 5.0);
    assert!(f.p > 1e-4 && f.tv < 0.02, "dropped rows and capped steps: {f:?}");
}

/// Neither rule emits a token the trunk rules out: one that is masked, that a truncation drops, or that
/// has no weight at the temperature. That holds at every temperature there is and whatever the drafter
/// declares, although only a drafter that keeps the contract of `DraftDists` gets the distribution.
#[test]
fn no_rule_emits_a_token_the_trunk_rules_out() {
    /// Any finite number that is not negative, small ones as often as large ones.
    fn any(rng: &mut SplitMix64) -> f32 {
        f32::from_bits(rng.below(f32::MAX.to_bits() as u64 + 1) as u32)
    }
    let mut rng = SplitMix64(0xC01D);
    let mut v = Verifier::new(V);
    let (mut verified, mut accepted, mut refused) = ([0u32; 2], [0usize; 2], 0u32);
    for trial in 0..60_000u32 {
        let params = SamplingParams {
            temperature: [any(&mut rng), 1e-39, 0.2 + rng.unit() as f32][trial as usize % 3],
            top_k: rng.below(4) as u32,
            top_p: [1.0, 0.9, 0.5][rng.below(3) as usize],
            min_p: [0.0, 0.05][rng.below(2) as usize],
            seed: rng.next_u64(),
            draw: [Draw::InverseCdf, Draw::GumbelMax][rng.below(2) as usize],
        };
        let mut tree = DraftTree::new(0);
        for _ in 0..rng.below(8) {
            // A token its parent row already has is refused.
            let _ = tree.push(rng.below(tree.rows() as u64) as usize, rng.below(V as u64) as TokenId, 0.5, Sources::OTHER);
        }
        // Coarse logits, so that some tie, and one token in four masked, but not all of a row.
        let logits: Vec<[f32; V]> = (0..tree.rows())
            .map(|_| {
                let mut row = std::array::from_fn(|_| if rng.below(4) == 0 { f32::NEG_INFINITY } else { (rng.normal() * 8.0).round() as f32 / 4.0 });
                row[rng.below(V as u64) as usize] = 1.0;
                row
            })
            .collect();
        let dists = Dists {
            weights: (0..tree.rows()).map(|_| std::array::from_fn(|_| if rng.below(4) == 0 { 0.0 } else { any(&mut rng) })).collect(),
            declared: (0..tree.rows()).map(|_| rng.below(4) > 0).collect(),
            deterministic: (0..tree.rows()).map(|_| rng.below(3) as usize).collect(),
        };
        for (at, rule) in [Rule::Equality, Rule::Residual(&dists)].into_iter().enumerate() {
            let state = StepState { position: BASE, ring_base: 0, ring_entries: MAX_ROWS as u32 + 1, checkpoint_grid: 64 };
            let input = VerifyInput { params, rule, stop_ids: &[], max_emit: MAX_ROWS, live: u64::MAX, state };
            let out = match v.verify(&tree, &DenseRows { data: logits.as_flattened(), vocab: V }, &input) {
                Ok(out) => out,
                // A child said to be drawn from weights that have none for it.
                Err(SpecError::Draft(_)) if at == 1 => {
                    refused += 1;
                    continue;
                }
                Err(e) => panic!("trial {trial}: {e}"),
            };
            for (&row, &token) in out.path().iter().zip(out.emitted()) {
                let p = kept(&logits[row as usize], &params);
                assert!(
                    p[token as usize] > 0.0,
                    "trial {trial}, {rule:?}, {params:?}: row {row} emits {token} of {p:?}, declared {:?}",
                    dists.weights[row as usize]
                );
            }
            verified[at] += 1;
            accepted[at] += out.accepted();
        }
    }
    assert!(verified[1] > 40_000 && refused > 5_000 && accepted.iter().all(|&a| a > 10_000), "{verified:?} verified, {refused} refused, {accepted:?} accepted");
}

/// The rejection rule at one row (docs/V2_SPEC_TREE.md §5.3), written out over lists: `p` is what the trunk's
/// sampler keeps, `q` what the drafter declares, and the first `deterministic` of the `children` are no draws
/// from it. Returns the token that is emitted and the child that was accepted for it.
fn rejection(p: &[(TokenId, f64)], q: &[(TokenId, f32)], deterministic: usize, children: &[TokenId], seed: u64, position: u64) -> (TokenId, Option<usize>) {
    fn scaled(w: Vec<(TokenId, f64)>) -> Vec<(TokenId, f64)> {
        let z: f64 = w.iter().map(|x| x.1).sum();
        w.into_iter().map(|(t, x)| (t, x / z)).collect()
    }
    // A token has the weight of all its entries.
    let of = |w: &[(TokenId, f64)], token| w.iter().filter(|x| x.0 == token).map(|x| x.1).sum::<f64>();
    let mut p = p.to_vec();
    let mut q = scaled(q.iter().map(|&(t, w)| (t, w as f64)).collect());
    for (rank, &x) in children.iter().enumerate() {
        let draw = rank >= deterministic;
        if uniform53(seed, position, STREAM_ACCEPT, rank as u32) < if draw { of(&p, x) / of(&q, x) } else { of(&p, x) } {
            return (x, Some(rank));
        }
        p = scaled(p.iter().map(|&(t, w)| (t, if draw { (w - of(&q, t)).max(0.0) } else { w * f64::from(t != x) })).collect());
        q = scaled(q.into_iter().filter(|w| w.0 != x).collect());
    }
    let (u, mut cum) = (uniform53(seed, position, STREAM_RESIDUAL, 0), 0.0);
    let drawn = p.iter().find(|x| {
        cum += x.1;
        u < cum
    });
    (drawn.expect("a residual sums to 1").0, None)
}

/// The rule finds the drafter's tokens among the trunk's however the two are listed: in no order, some of
/// them on one side alone, and one token more than once.
#[test]
fn the_rejection_rule_is_the_one_written_out() {
    struct Lists<'a>(&'a [TokenId], &'a [f32], usize);
    impl DraftDists for Lists<'_> {
        fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
            Some((self.0, self.1))
        }
        fn deterministic(&self, _: usize) -> usize {
            self.2
        }
    }
    let mut rng = SplitMix64(0x0DD);
    let mut v = Verifier::new(400);
    let (mut accepted, mut residual, mut twice) = ([0u32; 4], 0u32, 0u32);
    for trial in 0..8_000u64 {
        // Tokens from a range that both lists cover in part: a few, of which a late child is often the one that
        // is accepted, or hundreds. The row's are distinct.
        let few = rng.below(2) == 0;
        let range = 4 + rng.below(if few { 8 } else { 400 });
        let mut ids: Vec<TokenId> = (0..range).filter(|_| rng.below(3) > 0).map(|t| (t * 7_919 % 100_003) as TokenId).collect();
        (1..ids.len()).for_each(|i| ids.swap(i, rng.below(i as u64 + 1) as usize));
        ids.truncate(400);
        if ids.is_empty() {
            continue;
        }
        let logits: Vec<f32> = ids.iter().map(|_| if rng.below(8) == 0 { f32::NEG_INFINITY } else { (rng.normal() * 2.0) as f32 }).collect();
        if logits.iter().all(|l| l.is_infinite()) {
            continue;
        }
        let q: Vec<(TokenId, f32)> = (0..1 + rng.below(300))
            .map(|_| ((rng.below(range) * 7_919 % 100_003) as TokenId, if rng.below(10) == 0 { 0.0 } else { (rng.normal() * 1.5).exp() as f32 }))
            .collect();
        let (names, weights): (Vec<TokenId>, Vec<f32>) = q.iter().copied().unzip();
        if weights.iter().all(|&w| w == 0.0) {
            continue;
        }
        let params = SamplingParams {
            temperature: 0.5 + rng.unit() as f32,
            top_k: [0, 5, 60][rng.below(3) as usize],
            top_p: [1.0, 0.9][rng.below(2) as usize],
            min_p: [0.0, 0.02][rng.below(2) as usize],
            seed: trial,
            draw: Draw::InverseCdf,
        };
        let (mut kept, mut probs) = (vec![0; ids.len()], vec![0.0; ids.len()]);
        let n = v.kept_distribution(Row::Sparse { ids: &ids, logits: &logits }, &params, &mut kept, &mut probs).unwrap();
        // The row's best token or none, then what the drafter draws.
        let first = &kept[..rng.below(2) as usize];
        let mut drawn = [0; 3];
        let m = sample_children(&names, &weights, first, trial, BASE + 1, &mut drawn);
        let children = [first, &drawn[..m]].concat();
        if children.is_empty() {
            continue;
        }
        let mut tree = DraftTree::new(0);
        children.iter().for_each(|&t| assert!(tree.push(0, t, 0.5, Sources::MTP).is_ok()));
        // Whatever stands below an accepted child: only row 0 is looked at.
        let counts = vec![ids.len() as u32; tree.rows()];
        let rows = SparseRows { ids: &ids.repeat(tree.rows()), logits: &logits.repeat(tree.rows()), counts: &counts, stride: ids.len() };
        let state = StepState { position: BASE, ring_base: 0, ring_entries: 9, checkpoint_grid: 64 };
        let lists = Lists(&names, &weights, first.len());
        let input = VerifyInput { params, rule: Rule::Residual(&lists), stop_ids: &[], max_emit: 2, live: u64::MAX, state };
        let out = v.verify(&tree, &rows, &input).unwrap();
        let p: Vec<(TokenId, f64)> = kept[..n].iter().copied().zip(probs[..n].iter().copied()).collect();
        let (token, child) = rejection(&p, &q, first.len(), &children, trial, BASE + 1);
        assert_eq!((out.emitted()[0], out.path().get(1).map(|&row| row as usize - 1)), (token, child), "trial {trial}: {children:?}, {params:?}");
        twice += u32::from(children.iter().any(|t| names.iter().filter(|n| *n == t).count() > 1));
        match child {
            Some(rank) => accepted[rank] += 1,
            None => residual += 1,
        }
    }
    assert!(accepted.iter().all(|&n| n > 100) && residual > 500 && twice > 1_000, "{accepted:?} accepted, {residual} refused, {twice} listed twice");
}

/// A drafter that adds up what two sources say need not merge them. A token that is listed twice is drawn as
/// often as both entries say, and has to be verified by both.
#[test]
fn a_token_declared_twice_has_the_weight_of_both_entries() {
    struct Twice([f32; V + 2]);
    const LISTED: [TokenId; V + 2] = [0, 1, 2, 3, 4, 3, 0];
    impl DraftDists for Twice {
        fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
            Some((&LISTED, &self.0))
        }
    }
    let toy = Toy::new();
    let want = kept(toy.trunk(&START), &PLAIN);
    let q = softmax(toy.drafter(&START), 1.0);
    // Half of the weight of tokens 0 and 3 stands in a second entry.
    let declared = Twice([q[0] / 2.0, q[1], q[2], q[3] / 2.0, q[4], q[3] / 2.0, q[0] / 2.0]);
    let mut v = Verifier::new(V + 2);
    let data = toy.trunk(&START).repeat(3);
    for children in [1, 2] {
        let mut counts = [0u64; V];
        for seed in 0..150_000u64 {
            let mut drawn = [0; 2];
            let n = sample_children(&LISTED, &declared.0, &[], seed, BASE + 1, &mut drawn[..children]);
            let tree = DraftTree::from_parents(0, &drawn[..n], &[0, 0][..n]).unwrap();
            let state = StepState { position: BASE, ring_base: 0, ring_entries: 9, checkpoint_grid: 64 };
            let input =
                VerifyInput { params: SamplingParams { seed, ..PLAIN }, rule: Rule::Residual(&declared), stop_ids: &[], max_emit: 1, live: u64::MAX, state };
            counts[v.verify(&tree, &DenseRows { data: &data, vocab: V }, &input).unwrap().emitted()[0] as usize] += 1;
        }
        let f = fit(&counts, &want, 5.0);
        assert!(f.p > 1e-4 && f.tv < 0.006, "{children} children: {f:?}");
    }
}

#[test]
fn acceptance_is_what_theory_says_for_each_rule() {
    let toy = Toy::new();
    let p = kept(toy.trunk(&START), &PLAIN);
    let q: [f64; V] = softmax(toy.drafter(&START), 1.0).map(|x| x as f64);
    // One draft from the drafter's distribution.
    let independent: f64 = (0..V).map(|i| p[i] * q[i]).sum();
    let coupled: f64 = (0..V).map(|i| 1.0 / (0..V).map(|j| (p[j] / p[i]).max(q[j] / q[i])).sum::<f64>()).sum();
    let rejection: f64 = (0..V).map(|i| p[i].min(q[i])).sum();
    assert!(independent < coupled && coupled < rejection, "{independent} {coupled} {rejection}");
    // The toy drafter is at total-variation distance 0.050 from the toy trunk (docs/V2_SPEC_TREE.md §5.3).
    assert_eq!([independent, coupled, rejection, rejection - coupled].map(|x| format!("{x:.3}")), ["0.424", "0.931", "0.950", "0.019"]);
    // One step per trial, free to emit two tokens: the draft is accepted or it is not.
    let trials = 100_000u64;
    let measure = |params: SamplingParams, residual: bool, drafts: Drafts| {
        let mut run = Run::new(&toy, params, residual, drafts);
        run.max_steps = 1;
        for seed in 0..trials {
            run.params.seed = seed ^ 0x00AC_CE97;
            run.decode(2);
        }
        assert_eq!(run.root_children, trials);
        run.root_accepted as f64 / trials as f64
    };
    let gumbel = SamplingParams { draw: Draw::GumbelMax, ..PLAIN };
    for (what, got, want) in [
        ("an independent draft under equality", measure(PLAIN, false, Drafts::Independent), independent),
        ("a coupled draft under equality", measure(gumbel, false, Drafts::Coupled(1)), coupled),
        ("a sampled draft under rejection", measure(PLAIN, true, Drafts::Sampled(&[1])), rejection),
    ] {
        // Four standard deviations of a proportion over 100,000 trials are under 0.0064.
        assert!((got - want).abs() < 0.0064, "{what}: accepted {got}, expected {want}");
    }
}

#[test]
fn the_tests_see_a_rule_that_is_wrong() {
    let toy = Toy::new();
    // The drafter's two most probable tokens, verified as if they had been drawn from its
    // distribution: the first is accepted far too often.
    let want = joint(&toy, &PLAIN, 3);
    let (counts, _, _) = histogram(&toy, PLAIN, true, Drafts::TopDeclaredSampled(2), 150_000, |_, _| {});
    let f = fit(&counts, &want, 5.0);
    assert!(f.p < 1e-12 && f.tv > 0.05, "deterministic children declared as draws: {f:?}");
    // The classic mistake: on a rejection, sample from the target again instead of the residual.
    let p = kept(toy.trunk(&START), &PLAIN);
    let q = softmax(toy.drafter(&START), 1.0);
    let mut v = Verifier::new(V);
    let mut counts = [0u64; V];
    for seed in 0..150_000u64 {
        let mut child = [0; 1];
        sample_children(&IDS, &q, &[], seed, BASE + 1, &mut child);
        let s = child[0] as usize;
        let accept = uniform53(seed, BASE + 1, STREAM_ACCEPT, 0) < (p[s] / q[s] as f64).min(1.0);
        let token =
            if accept { s as TokenId } else { v.sample_row(Row::Dense(toy.trunk(&START)), &SamplingParams { seed: seed ^ 0xBAD, ..PLAIN }, BASE + 1).unwrap() };
        counts[token as usize] += 1;
    }
    let wrong = fit(&counts, &p, 5.0);
    assert!(wrong.p < 1e-12, "resampling from the target: {wrong:?}");
    // The same drafts under the rule as implemented.
    let (counts, _, _) = histogram(&toy, PLAIN, true, Drafts::Sampled(&[1]), 150_000, |_, _| {});
    let right = fit(&first_token(&counts), &first_token_probs(&want), 5.0);
    assert!(right.p > 1e-4 && right.tv < 0.006 && wrong.tv > 3.0 * right.tv, "{right:?} against {wrong:?}");
}

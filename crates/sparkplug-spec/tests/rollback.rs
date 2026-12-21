//! The state a step leaves behind (docs/V2_SPEC_TREE.md §5.4 and §7), end to end.
//!
//! A toy model stands in for the trunk. It has what matters about the real one: a KV arena whose
//! rows a row reads through its attention set, and a recurrent state a row takes over from its
//! parent row through the state ring. It reads nothing but the window record a device would read
//! ([`SpkTreeWindow`]) and its logits depend on every KV row and state it was given, so a wrong
//! mask, a wrong arena index, a wrong parent row or a wrong rollback index changes the tokens.
//!
//! Each run goes through the whole pipeline — lookup drafter and a second drafter merged into
//! one tree, the co-routing planner dropping rows under a budget, verification, rollback — and is
//! held to the engine's invariants (ARCHITECTURE.md §7.2):
//!
//! - **I3** after every step the state is the state of the emitted tokens and nothing else;
//! - **I6** KV rows below `context_len` are never rewritten;
//! - **I7** a GDP checkpoint at grid position `P` is the state after tokens `[0, P)`;
//! - **I8** the tokens do not depend on K, on the tree or on which rows were dropped.
use sparkplug_spec::coroute::{CoRoutePolicy, CoRouter, ExpertFormat, RouterConfig};
use sparkplug_spec::lookup::{LookupConfig, LookupIndex};
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::tree::{DraftTree, Sources, SpkTreeWindow, TreeBuilder};
use sparkplug_spec::verify::{DenseRows, DraftDists, Draw, Rule, SamplingParams, StepState, Verifier, VerifyInput};
use sparkplug_spec::{TokenId, MAX_ROWS};

const V: usize = 12;
const RING: u32 = 20;
const GRID: u32 = 16;
const EXPERTS: usize = 64;
const TOP_K: usize = 4;

fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a ^ b.rotate_left(29)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The KV row of a token at a position, and the state after a token.
fn kv_row(token: TokenId, position: u64) -> u64 {
    mix(token as u64 + 1, position.wrapping_mul(0xD6E8_FEB8_6659_FD93))
}
fn next_state(state: u64, token: TokenId) -> u64 {
    mix(state, 0xABCD ^ token as u64)
}
const STATE_0: u64 = 0x5EED;

/// The state of one sequence, as the engine keeps it.
struct Slot {
    /// KV arena: slot `i` holds the row of position `i`; slots at and beyond `position` are stale.
    arena: Vec<u64>,
    /// A digest of `arena[..position]`: what attention over the committed context reads.
    context: u64,
    ring: Vec<u64>,
    ring_base: u32,
    /// Position of the next step's row 0, which is also the number of committed KV rows.
    position: u64,
    /// The last emitted token: row 0 of the next step.
    root: TokenId,
    checkpoints: Vec<(u64, u64)>,
    garbage: SplitMix64,
}

impl Slot {
    /// A slot after the prefill of `prompt`: every token but the last is committed.
    fn prefilled(prompt: &[TokenId]) -> Self {
        let mut s = Slot {
            arena: vec![0; prompt.len() + 400],
            context: 0,
            ring: vec![0; RING as usize],
            ring_base: 7,
            position: 0,
            root: prompt[0],
            checkpoints: vec![],
            garbage: SplitMix64(0xDEAD),
        };
        s.ring[7] = STATE_0;
        for (i, &t) in prompt[..prompt.len() - 1].iter().enumerate() {
            s.arena[i] = kv_row(t, i as u64);
            s.context = mix(s.context, s.arena[i]);
            let state = next_state(s.ring[s.ring_base as usize], t);
            s.ring_base = (s.ring_base + 1) % RING;
            s.ring[s.ring_base as usize] = state;
            s.position = i as u64 + 1;
            if s.position % GRID as u64 == 0 {
                s.checkpoints.push((s.position, state));
            }
        }
        s.root = prompt[prompt.len() - 1];
        s
    }

    /// The trunk on one window. Row `r` writes its KV row at slot `position + r` and its state
    /// at ring entry `ring_base + 1 + r`; its logits are a function of the committed context, of
    /// the KV rows its attention set names, in row order, and of the state it wrote. Rows that
    /// are not live write garbage and produce NaN.
    fn trunk(&mut self, w: &SpkTreeWindow, logits: &mut Vec<f32>) {
        logits.clear();
        for r in 0..w.rows as usize {
            let slot = self.position as usize + r;
            let entry = ((self.ring_base + 1 + r as u32) % RING) as usize;
            if w.live >> r & 1 == 0 {
                self.arena[slot] = self.garbage.next_u64();
                self.ring[entry] = self.garbage.next_u64();
                logits.extend([f32::NAN; V]);
                continue;
            }
            self.arena[slot] = kv_row(w.window_ids[r], self.position + w.depth[r] as u64);
            let mut attention = self.context;
            for j in 0..w.rows as usize {
                if w.attend[r] >> j & 1 == 1 {
                    attention = mix(attention, self.arena[self.position as usize + j]);
                }
            }
            let before = if r == 0 { self.ring[self.ring_base as usize] } else { self.ring[((self.ring_base + 1 + w.parent[r] as u32) % RING) as usize] };
            let state = next_state(before, w.window_ids[r]);
            self.ring[entry] = state;
            let mut rng = SplitMix64(mix(attention, state));
            logits.extend((0..V).map(|_| (rng.normal() * 2.0) as f32));
        }
    }

    /// The trunk's own greedy continuation of the next `n` positions: a drafter that agrees with
    /// the trunk as far as a drafter can.
    fn rollout(&self, n: usize) -> Vec<(TokenId, f32)> {
        let (mut context, mut state, mut token) = (self.context, self.ring[self.ring_base as usize], self.root);
        let mut out = vec![];
        for d in 0..n {
            context = mix(context, kv_row(token, self.position + d as u64));
            state = next_state(state, token);
            let mut rng = SplitMix64(mix(context, state));
            let logits: Vec<f32> = (0..V).map(|_| (rng.normal() * 2.0) as f32).collect();
            token = (0..V).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }) as TokenId;
            out.push((token, 0.9));
        }
        out
    }

    /// Applies what verification returned: the only writes a commit makes.
    fn commit(&mut self, outcome: &sparkplug_spec::Outcome) {
        let r = &outcome.rollback;
        assert_eq!((r.prev_position, r.prev_ring_base), (self.position, self.ring_base));
        for m in r.moves() {
            assert!(m.src > m.dst && m.dst >= 1, "a move goes down and never touches row 0: {m:?}");
            self.arena[self.position as usize + m.dst as usize] = self.arena[self.position as usize + m.src as usize];
        }
        for c in outcome.checkpoints() {
            self.checkpoints.push((c.position, self.ring[c.ring_entry as usize]));
        }
        for slot in self.position..r.context_len {
            self.context = mix(self.context, self.arena[slot as usize]);
        }
        self.position = r.position;
        self.ring_base = r.ring_base;
        self.root = outcome.bonus();
    }

    /// I3, I6 and I7 against the token history `tokens` (prompt and emitted tokens).
    fn check(&self, tokens: &[TokenId]) {
        assert_eq!(self.position as usize, tokens.len() - 1, "all tokens but the next row 0 are committed");
        assert_eq!(self.root, tokens[tokens.len() - 1]);
        let (mut context, mut state) = (0u64, STATE_0);
        let mut grid = vec![];
        for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
            assert_eq!(self.arena[i], kv_row(t, i as u64), "the KV row of position {i}");
            context = mix(context, self.arena[i]);
            state = next_state(state, t);
            if (i as u64 + 1) % GRID as u64 == 0 {
                grid.push((i as u64 + 1, state));
            }
        }
        assert_eq!(self.context, context);
        assert_eq!(self.ring[self.ring_base as usize], state, "the ring base holds the state of the committed tokens");
        assert_eq!(self.checkpoints, grid, "one checkpoint per grid position, each the state of the tokens before it");
    }
}

/// What a run does besides K = 0.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    K0,
    /// Draft trees, rows dropped under an expert budget, the equality rule.
    Trees,
    /// A chain of deterministic drafts, the trunk's own greedy continuation, under the rejection rule.
    Rejection,
}

struct Deterministic;
impl DraftDists for Deterministic {
    fn dist(&self, _: usize) -> Option<(&[TokenId], &[f32])> {
        None
    }
}

#[derive(Default)]
struct Tally {
    steps: u64,
    emitted: u64,
    moved: u64,
    cut: u64,
    dropped: u64,
    rows: u64,
    jumps: u64,
    saved_bytes: u64,
}

/// Decodes `len` tokens after `prompt`. `oracle` is the K = 0 continuation when known: the
/// second drafter proposes from it, wrongly one time in four.
fn run(prompt: &[TokenId], len: usize, params: SamplingParams, mode: Mode, oracle: Option<&[TokenId]>, tally: &mut Tally) -> Vec<TokenId> {
    let mut slot = Slot::prefilled(prompt);
    let mut tokens = prompt.to_vec();
    let mut rng = SplitMix64(params.seed ^ 0x7EE5);
    let mut lookup = LookupIndex::new(LookupConfig { capacity: 1024, ..LookupConfig::default() }).unwrap();
    lookup.extend(prompt);
    let mut builder = TreeBuilder::new(96);
    let mut router = CoRouter::new(EXPERTS, TOP_K, MAX_ROWS, 16).unwrap();
    let mut verifier = Verifier::new(V);
    let mut tree = DraftTree::new(0);
    let mut window = SpkTreeWindow::zeroed();
    let mut logits = vec![];
    let bias = [0.0f32; EXPERTS];
    slot.check(&tokens);
    while tokens.len() < prompt.len() + len {
        let emitted = tokens.len() - prompt.len();
        tree.reset(slot.root);
        if mode != Mode::K0 {
            builder.begin(slot.root);
            // The lookup drafter: the chain of the longest match and one alternative.
            lookup.propose(&mut builder, 5, 2);
            // A second drafter that is right three times in four, and a few stray drafts.
            if let Some(future) = oracle {
                let mut at = builder.root();
                for &t in future[emitted..].iter().take(1 + rng.below(4) as usize) {
                    let draft = if rng.below(4) == 0 { rng.below(V as u64) as TokenId } else { t };
                    match builder.add_child(at, draft, 0.6, Sources::MTP) {
                        Some(node) => at = node,
                        None => break,
                    }
                }
            }
            for _ in 0..rng.below(4) {
                builder.add_child(builder.root(), rng.below(V as u64) as TokenId, 0.1 + 0.2 * rng.unit() as f32, Sources::EAGLE);
            }
            if mode == Mode::Rejection {
                builder.begin(slot.root);
                builder.add_chain(builder.root(), &slot.rollout(5), Sources::MTP);
                builder.build_chain(5, &mut tree);
            } else {
                builder.build_dynamic(1 + rng.below(15) as usize, 0.0, &mut tree);
            }
            tree.validate().unwrap();
        }
        // The planner drops the rows that do not fit an expert budget drawn for the step.
        let rows = tree.rows();
        let shared: Vec<f32> = (0..EXPERTS).map(|_| rng.normal() as f32 * 2.0).collect();
        let gate: Vec<f32> = (0..rows * EXPERTS).map(|i| shared[i % EXPERTS] + rng.normal() as f32).collect();
        router.route(&gate, &bias, &RouterConfig::NEMOCHONK, rows).unwrap();
        let policy = if mode == Mode::Trees { CoRoutePolicy::DropRows { max_experts: 4 + rng.below(30) as usize } } else { CoRoutePolicy::Exact };
        let report = router.plan(&tree, u64::MAX, policy, 0, ExpertFormat::W25).unwrap();
        assert_eq!(router.altered(), 0);
        tree.fill_window(router.live_out(), &mut window);
        assert_eq!(window.live, router.live_out());
        slot.trunk(&window, &mut logits);
        let input = VerifyInput {
            params,
            rule: if mode == Mode::Rejection { Rule::Residual(&Deterministic) } else { Rule::Equality },
            stop_ids: &[],
            max_emit: prompt.len() + len - tokens.len(),
            live: window.live,
            state: StepState { position: slot.position, ring_base: slot.ring_base, ring_entries: RING, checkpoint_grid: GRID },
        };
        let outcome = verifier.verify(&tree, &DenseRows { data: &logits, vocab: V }, &input).unwrap();
        // I6: the commit writes at slots of this step only; `check` then compares every row below.
        slot.commit(&outcome);
        tokens.extend(outcome.emitted());
        lookup.extend(outcome.emitted());
        slot.check(&tokens);
        tally.steps += 1;
        tally.emitted += outcome.n_emit() as u64;
        tally.moved += !outcome.rollback.moves().is_empty() as u64;
        tally.cut += outcome.live_cut as u64;
        tally.dropped += report.dropped_rows as u64;
        tally.rows += rows as u64;
        tally.jumps += tree.jumps() as u64;
        tally.saved_bytes += report.saved_bytes;
    }
    tokens[prompt.len()..].to_vec()
}

/// A prompt with repeats in it, so that the lookup drafter has something to find.
fn prompt(rng: &mut SplitMix64) -> Vec<TokenId> {
    let mut p: Vec<TokenId> = (0..10 + rng.below(30)).map(|_| rng.below(V as u64) as TokenId).collect();
    let again: Vec<TokenId> = p[2..8].to_vec();
    p.extend(again);
    p
}

#[test]
fn trees_dropped_rows_and_rollback_leave_the_k0_state_and_the_k0_tokens() {
    let mut rng = SplitMix64(2024);
    let (mut k0, mut spec) = (Tally::default(), Tally::default());
    for trial in 0..300u64 {
        let prompt = prompt(&mut rng);
        let draw = if trial % 2 == 0 { Draw::InverseCdf } else { Draw::GumbelMax };
        let params = match trial % 3 {
            0 => SamplingParams::greedy(),
            1 => SamplingParams { draw, ..SamplingParams::sampled(0.8, rng.next_u64()) },
            _ => SamplingParams { top_p: 0.9, min_p: 0.02, top_k: 8, draw, ..SamplingParams::sampled(1.1, rng.next_u64()) },
        };
        let reference = run(&prompt, 120, params, Mode::K0, None, &mut k0);
        // I8: any tree, any rows dropped, the same tokens. I3, I6 and I7 are checked at every step.
        assert_eq!(run(&prompt, 120, params, Mode::Trees, Some(&reference), &mut spec), reference, "trial {trial}");
    }
    assert_eq!((k0.emitted, k0.steps, k0.moved, k0.dropped), (36_000, 36_000, 0, 0));
    assert_eq!(spec.emitted, 36_000);
    // The runs exercised what they are meant to: steps of several tokens, accepted paths that
    // were not the first rows, branches, rows dropped by the budget, walks ended by a dropped row.
    let mean_a = spec.emitted as f64 / spec.steps as f64;
    assert!(mean_a > 2.0, "{mean_a} tokens per step");
    assert!(spec.moved > 400 && spec.cut > 800 && spec.dropped > 8_000 && spec.jumps > 15_000, "{} {} {} {}", spec.moved, spec.cut, spec.dropped, spec.jumps);
    assert!(spec.rows > 3 * spec.steps && spec.saved_bytes > 0);
}

#[test]
fn the_rejection_rule_leaves_the_state_of_what_it_emitted() {
    // Its tokens are not the K = 0 tokens (it preserves the distribution, not the sequence);
    // its state must still be exactly the state of the tokens it emitted, which `run` checks.
    let mut rng = SplitMix64(7);
    let mut tally = Tally::default();
    let mut differs = 0;
    for _ in 0..100 {
        let prompt = prompt(&mut rng);
        let params = SamplingParams::sampled(0.9, rng.next_u64());
        let reference = run(&prompt, 100, params, Mode::K0, None, &mut Tally::default());
        let got = run(&prompt, 100, params, Mode::Rejection, None, &mut tally);
        differs += (got != reference) as u32;
    }
    let mean_a = tally.emitted as f64 / tally.steps as f64;
    assert!(mean_a > 1.6 && differs > 90, "{mean_a} tokens per step, {differs} sequences differ");
    // At temperature 0 the rule is the equality rule: the same tokens again, and every draft accepted.
    let prompt = prompt(&mut rng);
    let reference = run(&prompt, 100, SamplingParams::greedy(), Mode::K0, None, &mut Tally::default());
    let mut greedy = Tally::default();
    assert_eq!(run(&prompt, 100, SamplingParams::greedy(), Mode::Rejection, None, &mut greedy), reference);
    assert_eq!(greedy.steps, 100 / 6 + 1, "six tokens a step: five drafts and the bonus");
}

#[test]
fn the_ring_needs_one_entry_per_row_and_one_for_the_base() {
    // With rows + 1 entries a step never overwrites the state it started from; with fewer it would.
    let tree = DraftTree::chain(1, &[2, 3, 4]).unwrap();
    let data = vec![0.0f32; 4 * V];
    let mut v = Verifier::new(V);
    let state = |ring_entries| StepState { position: 10, ring_base: 3, ring_entries, checkpoint_grid: GRID };
    let input = |ring_entries| VerifyInput {
        params: SamplingParams::greedy(),
        rule: Rule::Equality,
        stop_ids: &[],
        max_emit: 8,
        live: u64::MAX,
        state: state(ring_entries),
    };
    assert!(v.verify(&tree, &DenseRows { data: &data, vocab: V }, &input(4)).is_err());
    let out = v.verify(&tree, &DenseRows { data: &data, vocab: V }, &input(5)).unwrap();
    // The entries the rows wrote are 4, 0, 1 and 2: none is the base, 3.
    let written: Vec<u32> = (0..4).map(|r| (3 + 1 + r) % 5).collect();
    assert!(!written.contains(&3) && written.contains(&out.rollback.ring_base));
}

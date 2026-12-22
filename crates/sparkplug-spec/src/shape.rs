//! The shape of a window that several chains can fill (docs/V2_SPEC_TREE.md §4.5): the best of
//! them alone, or with branches where another one goes on differently.
//!
//! A sequence can hold several guesses at its next tokens: behind its longest match, in a copy that
//! broke, behind another occurrence of the same suffix, and from the MTP drafter. The best of them
//! is the **spine** of the window. Any other is worth rows only from the first token on that it does
//! not share with the spine, and only for the case that the spine is wrong there. How often it is
//! right *then* is a rate of its own ([`Rescues`]), lower than what the same draft is accepted with
//! at large: where one copy breaks, the text tends to be new. It is learned from every step that
//! shows it, whether the branch ran or not.
//!
//! [`TreeBuilder`] ranks the drafts of all chains by path probability, and the window is the prefix
//! of that ranking that is worth most in tokens less time. Behind a copy that holds that is a chain
//! of seven; behind a match that says little, a short spine and other first tokens beside it; and a
//! step in a batch, whose rows cost more, gets fewer of both.
use crate::acceptance::Cell;
use crate::lookup::{len_bucket, LEN_BUCKETS};
use crate::offer::{Chain, Source, MAX_CHAINS, MAX_WINDOW_DRAFTS};
use crate::tree::{DraftTree, Sources, TreeBuilder};
use crate::TokenId;

/// What a window of host drafts may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shape {
    /// One chain of lookup drafts.
    #[default]
    Chain,
    /// One chain, of all that the drafts at hand agree on: where two chains say the same it takes the
    /// surer one's word, and where one ends the other goes on. So it can start with the MTP drafts and
    /// go on with lookup drafts. It runs on any backend, but somebody has to show the drafter the MTP drafts
    /// ([`propose_chain`](crate::HybridDrafter::propose_chain)), which the engine does not.
    Joined,
    /// Branches too: for a backend that runs trees (docs/V2_SPEC_TREE.md §7.5).
    Tree,
}

/// Chains a window can be made of: those of [`Copies::offer`](crate::offer::Copies::offer), another
/// continuation of the suffix, and the MTP drafts.
pub(crate) const MAX_FILLING: usize = MAX_CHAINS + 2;

/// What an observation of a rescue keeps of its weight at the next one: a memory of 50.
const DECAY: f32 = 0.98;

/// How often the first draft of a branch is right where the drafts beside it are wrong, by the
/// source of the spine, that of the branch, and the tokens that speak for the branch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Rescues([[[Cell; LEN_BUCKETS]; Source::COUNT]; Source::COUNT]);

/// What a branch is known by: `(spine, branch, bucket of match length)`.
type Rescue = (Source, Source, usize);

impl Rescues {
    /// By the source of the branch and the tokens that speak for it.
    const PRIORS: [[f32; LEN_BUCKETS]; Source::COUNT] = [
        [0.18, 0.21, 0.29, 0.43, 0.55, 0.59, 0.60],
        [0.21, 0.38, 0.46, 0.46, 0.50, 0.50, 0.50],
        [0.11, 0.15, 0.20, 0.27, 0.28, 0.32, 0.32],
        [0.40; LEN_BUCKETS],
    ];

    fn rate(&self, (spine, branch, bucket): Rescue) -> f64 {
        self.0[spine as usize][branch as usize][bucket].rate(Self::PRIORS[branch as usize][bucket])
    }

    fn observe(&mut self, (spine, branch, bucket): Rescue, right: bool) {
        let cell = &mut self.0[spine as usize][branch as usize][bucket];
        cell.fade(DECAY);
        cell.observe(right);
    }
}

/// A chain that left the drafts already there.
#[derive(Debug, Clone, Copy)]
struct Branch {
    known_by: Rescue,
    /// Its first `shared` tokens are drafts of other chains.
    shared: usize,
    tokens: [TokenId; MAX_WINDOW_DRAFTS],
    /// The drafts beside its own first one that were there before it.
    beside: [TokenId; MAX_FILLING],
    n_beside: usize,
}

impl Branch {
    const NONE: Branch =
        Branch { known_by: (Source::Match, Source::Match, 0), shared: 0, tokens: [0; MAX_WINDOW_DRAFTS], beside: [0; MAX_FILLING], n_beside: 0 };
}

/// What a window comes to, before it is priced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Filled {
    pub drafts: usize,
    /// Rows whose parent is not the row before them.
    pub jumps: usize,
    /// Tokens the step is expected to emit.
    pub tokens: f64,
    /// The probability that a whole path of lookup drafts holds: the copy goes on, and the next
    /// step needs no MTP drafts.
    pub runs_on: f64,
}

/// Makes trees out of chains and learns what their branches are worth.
#[derive(Debug, Clone)]
pub(crate) struct Shapes {
    builder: TreeBuilder,
    rescues: Rescues,
    branches: [Branch; MAX_FILLING],
    n: usize,
}

impl Shapes {
    pub fn new() -> Self {
        Shapes { builder: TreeBuilder::new(MAX_FILLING * MAX_WINDOW_DRAFTS), rescues: Rescues::default(), branches: [Branch::NONE; MAX_FILLING], n: 0 }
    }

    pub fn memory_bytes(&self) -> usize {
        self.builder.memory_bytes()
    }

    pub fn rescues(&self) -> &Rescues {
        &self.rescues
    }

    /// A new sequence. What was learned stays.
    pub fn clear(&mut self) {
        self.n = 0;
    }

    /// Forgets everything.
    pub fn reset(&mut self) {
        self.n = 0;
        self.rescues = Rescues::default();
    }

    /// Takes the chains for the tokens behind `root`, the spine first, each up to `room` drafts deep,
    /// and ranks their drafts. Without `branches`, what leaves the spine is left out.
    pub fn fill(&mut self, root: TokenId, chains: &[Chain], room: usize, branches: bool) {
        self.n = 0;
        self.builder.begin(root);
        for chain in chains {
            self.add(chain, chains[0].source, room, branches);
        }
        self.builder.rank(room, 0.0);
    }

    /// Adds the drafts of `chain` from the first on that is not there yet.
    fn add(&mut self, chain: &Chain, spine: Source, room: usize, branches: bool) {
        let b = &mut self.builder;
        let from = if chain.source == Source::Mtp { Sources::MTP } else { Sources::LOOKUP };
        let drafts = chain.drafts.min(room);
        let (mut at, mut shared) = (b.root(), 0);
        while shared < drafts {
            let Some(place) = b.children(at).position(|c| b.token(c) == chain.tokens[shared]) else { break };
            // Two that say the same: the more confident one is right about it. But the first draft of a
            // branch is there for the case that the ones before it are wrong, which this one does not say.
            let conf = if place == 0 { chain.given[shared] } else { 0.0 };
            let Some(same) = b.add_child(at, chain.tokens[shared], conf as f32, from) else { return };
            (at, shared) = (same, shared + 1);
        }
        if shared == drafts {
            return;
        }
        let mut conf = chain.given[shared];
        if b.children(at).next().is_some() {
            if !branches {
                return;
            }
            let mut branch = Branch { known_by: (spine, chain.source, len_bucket(chain.len + shared as u32)), shared, tokens: chain.tokens, ..Branch::NONE };
            for beside in b.children(at) {
                branch.beside[branch.n_beside] = b.token(beside);
                branch.n_beside += 1;
            }
            conf = b.left(at) as f64 * self.rescues.rate(branch.known_by);
            self.branches[self.n] = branch;
            self.n += 1;
        }
        for i in shared..drafts {
            let Some(next) = b.add_child(at, chain.tokens[i], conf as f32, from) else { return };
            at = next;
            conf = chain.given.get(i + 1).copied().unwrap_or_default();
        }
    }

    /// The prefix of the ranking that is worth most, in drafts, and what it is worth.
    pub fn best(&self, mut worth: impl FnMut(&Filled) -> f64) -> (usize, f64) {
        let b = &self.builder;
        let mut best = (0, f64::NEG_INFINITY);
        let mut w = Filled { drafts: 0, jumps: 0, tokens: 1.0, runs_on: 0.0 };
        // What each draft adds to `runs_on` while no other follows it: behind MTP drafts there is
        // nothing to copy.
        let mut ends = [0.0; MAX_WINDOW_DRAFTS];
        for i in 0..b.ranked() {
            let path = b.ranked_path_prob(i) as f64;
            ends[i] = if b.ranked_sources(i).contains(Sources::LOOKUP) { path } else { 0.0 };
            w.drafts += 1;
            w.tokens += path;
            w.runs_on += ends[i];
            match b.ranked_parent(i) {
                _ if b.ranked_jump(i) => w.jumps += 1,
                Some(parent) => w.runs_on -= ends[parent],
                None => {}
            }
            let value = worth(&w);
            if value > best.1 {
                best = (w.drafts, value);
            }
        }
        best
    }

    /// Lays out the first `drafts` drafts of the ranking as a window.
    pub fn build(&mut self, drafts: usize, out: &mut DraftTree) {
        self.builder.build(drafts, out);
    }

    /// Compares the tokens the sequence went on with with the branches of the last
    /// [`fill`](Self::fill).
    pub fn learn(&mut self, emitted: &[TokenId]) {
        for b in &self.branches[..std::mem::take(&mut self.n)] {
            // The text came to the branch, and the drafts that were there before it were wrong.
            let Some(&token) = emitted.get(b.shared) else { continue };
            if emitted[..b.shared] == b.tokens[..b.shared] && !b.beside[..b.n_beside].contains(&token) {
                self.rescues.observe(b.known_by, token == b.tokens[b.shared]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::tree::NO_ROW;

    fn chain(source: Source, len: u32, drafts: &[(TokenId, f64)]) -> Chain {
        let mut c = Chain { source, len, drafts: drafts.len(), ..Chain::NONE };
        for (i, &(token, given)) in drafts.iter().enumerate() {
            (c.tokens[i], c.given[i]) = (token, given);
        }
        c
    }

    /// Tokens less a price per row and per jump.
    fn worth(row: f64, jump: f64) -> impl Fn(&Filled) -> f64 {
        move |w| w.tokens - w.drafts as f64 * row - w.jumps as f64 * jump
    }

    /// Tokens and parent rows of the best window of `chains`.
    fn best(s: &mut Shapes, chains: &[Chain], room: usize, row: f64) -> (Vec<TokenId>, Vec<u8>) {
        s.fill(1, chains, room, true);
        let mut t = DraftTree::new(0);
        s.build(s.best(worth(row, 0.01)).0, &mut t);
        t.validate().unwrap();
        (t.tokens().to_vec(), t.parents().to_vec())
    }

    #[test]
    fn the_shape_follows_the_confidence() {
        let mut s = Shapes::new();
        let other = chain(Source::Resumed, 3, &[(20, 0.4), (21, 0.8), (22, 0.8), (23, 0.8)]);
        // A copy that holds: a chain as deep as the room.
        let sure = chain(Source::Match, 20, &[(10, 0.95), (11, 0.95), (12, 0.95), (13, 0.95)]);
        assert_eq!(best(&mut s, &[sure, other], 4, 0.13), (vec![1, 10, 11, 12, 13], vec![NO_ROW, 0, 1, 2, 3]));
        // A match that says little: one draft of it, and the other way to go on beside it.
        let weak = chain(Source::Match, 1, &[(10, 0.3), (11, 0.4), (12, 0.5), (13, 0.5)]);
        let (tokens, parents) = best(&mut s, &[weak, other], 4, 0.13);
        assert_eq!((tokens, parents), (vec![1, 20, 21, 22, 10], vec![NO_ROW, 0, 1, 2, 0]), "0.7 × 0.46 for the other one, against 0.3");
        // Dearer rows, as in a batch: only the likelier of the two.
        assert_eq!(best(&mut s, &[weak, other], 4, 0.31), (vec![1, 20], vec![NO_ROW, 0]));
        // Rows for one draft only.
        assert_eq!(best(&mut s, &[weak, other], 1, 0.13).0, [1, 20]);
    }

    #[test]
    fn a_branch_starts_where_the_chains_part() {
        let mut s = Shapes::new();
        let spine = chain(Source::Match, 2, &[(10, 0.9), (11, 0.5), (12, 0.9), (13, 0.9)]);
        let other = chain(Source::Other, 2, &[(10, 0.9), (30, 0.9), (31, 0.9), (32, 0.9)]);
        s.fill(1, &[spine, other], 7, true);
        let mut t = DraftTree::new(0);
        s.build(6, &mut t);
        assert_eq!((t.tokens(), t.parents()), (&[1, 10, 11, 12, 13, 30, 31][..], &[NO_ROW, 0, 1, 2, 3, 1, 5][..]));
        // Behind a match of two and the token they share, the branch goes by three; it counts for the
        // half in which the spine is wrong.
        let rate = Rescues::PRIORS[Source::Other as usize][len_bucket(3)];
        assert!((t.conf(5) - 0.5 * rate).abs() < 1e-6 && t.conf(6) == 0.9, "{} then {}", t.conf(5), t.conf(6));
        // Chains that say the same are one, and one that says more goes on behind the other.
        let mtp = chain(Source::Mtp, 1, &[(10, 0.7), (11, 0.6)]);
        let (tokens, parents) = best(&mut s, &[mtp, spine], 7, 0.1);
        assert_eq!((tokens, parents), (vec![1, 10, 11, 12, 13], vec![NO_ROW, 0, 1, 2, 3]));
        assert_eq!(s.n, 0, "nothing branched");
    }

    /// What a window comes to is counted from the ranking as from the tree it becomes.
    #[test]
    fn a_prefix_of_the_ranking_is_priced_as_the_window_it_is() {
        let mut rng = SplitMix64(5);
        let mut s = Shapes::new();
        let sources = [Source::Match, Source::Resumed, Source::Other, Source::Mtp];
        let mut jumps = 0;
        for _ in 0..2_000 {
            let chains: Vec<Chain> = sources[..2 + rng.below(3) as usize]
                .iter()
                .map(|&source| {
                    let drafts: Vec<_> = (0..1 + rng.below(7)).map(|_| (rng.below(3) as TokenId, 0.05 + 0.9 * rng.unit())).collect();
                    chain(source, 1 + rng.below(9) as u32, &drafts)
                })
                .collect();
            let room = 1 + rng.below(7) as usize;
            s.fill(9, &chains, room, true);
            let mut priced = vec![];
            s.best(|w| {
                priced.push(*w);
                0.0
            });
            assert!(!priced.is_empty() && priced.len() <= room);
            let mut t = DraftTree::new(0);
            for (i, w) in priced.iter().enumerate() {
                s.build(i + 1, &mut t);
                t.validate().unwrap();
                assert_eq!((w.drafts, w.jumps), (t.drafts(), t.jumps()));
                let ends = |r: &usize| t.children(*r).next().is_none() && t.sources(*r).contains(Sources::LOOKUP);
                let runs_on: f32 = (1..t.rows()).filter(ends).map(|r| t.path_prob(r)).sum();
                assert!((w.tokens - 1.0 - t.expected_accepted() as f64).abs() < 1e-5 && (w.runs_on - runs_on as f64).abs() < 1e-5, "{w:?}, {t:?}");
                jumps += w.jumps;
            }
        }
        assert!(jumps > 2_000, "{jumps}");
    }

    #[test]
    fn a_branch_learns_from_the_steps_that_break_the_spine() {
        let mut s = Shapes::new();
        let spine = chain(Source::Match, 2, &[(10, 0.5), (11, 0.5), (12, 0.5)]);
        let other = chain(Source::Resumed, 4, &[(10, 0.5), (21, 0.5), (22, 0.5)]);
        let third = chain(Source::Other, 2, &[(10, 0.5), (31, 0.5)]);
        let rate = |s: &Shapes, source, len| s.rescues.rate((Source::Match, source, len_bucket(len)));
        let before = s.rescues.clone();
        // The spine holds, the text leaves both before they part, or the step ends there.
        for emitted in [&[10, 11, 7][..], &[9], &[10]] {
            s.fill(1, &[spine, other, third], 7, true);
            s.learn(emitted);
            assert_eq!(s.rescues, before, "{emitted:?} says nothing of the branches");
        }
        // The first branch is right: the second one was a guess for the case that it is not.
        s.fill(1, &[spine, other, third], 7, true);
        s.learn(&[10, 21, 22]);
        assert!(rate(&s, Source::Resumed, 5) > 0.46 && rate(&s, Source::Other, 3) == 0.20f32 as f64);
        // Neither is.
        let (first, second) = (rate(&s, Source::Resumed, 5), rate(&s, Source::Other, 3));
        s.fill(1, &[spine, other, third], 7, true);
        s.learn(&[10, 99]);
        assert!(rate(&s, Source::Resumed, 5) < first && rate(&s, Source::Other, 3) < second);
        // Told once: the tokens after them are not theirs.
        let known = s.rescues.clone();
        s.learn(&[10, 21]);
        s.fill(1, &[spine, other], 7, true);
        s.clear();
        s.learn(&[10, 21]);
        assert_eq!(s.rescues, known);
        s.reset();
        assert_eq!(s.rescues, before);
    }
}

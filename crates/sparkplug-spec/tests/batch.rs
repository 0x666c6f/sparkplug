//! Speculation decides how many tokens a step emits and never which: alone, in windows of every shape
//! (docs/V2_SPEC_TREE.md §4.5), and beside other streams in the programs of a batch (§7.6).
//!
//! A small engine runs requests of every kind on the toy model of `toy/mod.rs`: they arrive when they
//! like, predict their answer or something else, wait a step now and then, have a drafter or lose it to
//! another stream, end and make room.
//! What each has to emit is defined without any of that ([`Request::answer`]): token after token,
//! sampled at its position from the logits of all tokens before it. After every step
//!
//! - a stream's slot is in the state of its own tokens and nothing else (I3, I6 and I7 of
//!   ARCHITECTURE.md §7.2), and no row was written past its end;
//! - a stream's drafter is what one of its own would be, that no other stream ever had: it offers the
//!   same drafts and expects the same of them.
use sparkplug_spec::projection::{Head, StepModel};
use sparkplug_spec::rng::SplitMix64;
use sparkplug_spec::tree::{DraftTree, SpkTreeWindow};
use sparkplug_spec::verify::{DenseRows, Draw, Outcome, Row, Rule, SamplingParams, StepState, Verifier, VerifyInput};
use sparkplug_spec::{
    Ask, BatchConfig, BatchCosts, Coordinator, Depth, DrafterPool, HybridConfig, HybridDrafter, Lease, LookupConfig, MtpDrafts, Packing, Plan, Shape, TokenId,
};

mod toy;
use toy::{logits_after, mix, Lean, Slot, GRID, RING, V};

/// What the model reads for a prompt that is empty. The drafter is not told of it.
const BOS: TokenId = 3;

#[derive(Debug, Clone)]
struct Request {
    prompt: Vec<TokenId>,
    params: SamplingParams,
    lean: Lean,
    /// The most tokens it may emit, and those that end it.
    emit: usize,
    stop: Vec<TokenId>,
    /// The most drafts of its windows.
    k: usize,
    /// Whether it takes a lookup drafter.
    lookup: bool,
    /// What it says its answer will be: how many of 8 tokens are right. `None` when it says nothing.
    predicts: Option<u64>,
    /// The most drafts the MTP drafter makes for it at once, and how many of 8 are right. `None` when it
    /// runs without that drafter.
    mtp: Option<(usize, u64)>,
    /// Streams of different classes cannot share a program.
    class: u32,
}

impl Request {
    /// A request nobody has thought of.
    fn any(rng: &mut SplitMix64) -> Self {
        let mut one_of = |of: &[u64]| of[rng.below(of.len() as u64) as usize];
        let params = SamplingParams {
            temperature: one_of(&[0, 0, 7, 13]) as f32 / 10.0,
            top_k: one_of(&[0, 0, 4]) as u32,
            top_p: one_of(&[10, 10, 9]) as f32 / 10.0,
            min_p: one_of(&[0, 0, 5]) as f32 / 100.0,
            draw: [Draw::InverseCdf, Draw::GumbelMax][one_of(&[0, 1]) as usize],
            seed: one_of(&[1, 2, 3]) << 32 | one_of(&[4, 5, 6]),
        };
        let lean = Lean { stride: one_of(&[1, 5, 7, 11]) as u32, by: one_of(&[0, 4, 8, 20]) as f32 };
        let emit = one_of(&[1, 2, 3, 9, 40, 90, 120]) as usize;
        let k = one_of(&[0, 2, 7, 7, 7]) as usize;
        let mtp = [None, Some((1, 5)), Some((2, 5)), Some((2, 0)), Some((3, 8))][one_of(&[0, 1, 2, 3, 4]) as usize];
        let (lookup, class, stops) = (one_of(&[0, 1, 1, 1, 1]) == 1, one_of(&[0, 0, 0, 1]) as u32, one_of(&[0, 0, 0, 1]));
        let predicts = [None, None, None, Some(0), Some(7), Some(8)][one_of(&[0, 1, 2, 3, 4, 5]) as usize];
        let stop = (0..stops).map(|_| token(rng)).collect();
        Request { prompt: prompt(rng, lean.stride), params, lean, emit, stop, k, lookup, predicts, mtp, class }
    }

    /// Its prediction, given its answer: some tokens are others, some are missing.
    fn prediction(&self, answer: &[TokenId]) -> Vec<TokenId> {
        let mut rng = SplitMix64(mix(self.params.seed, answer.len() as u64));
        let mut say = |t: TokenId, right: u64| if rng.below(8) < right { Some(t) } else { Some(token(&mut rng)).filter(|t| t % 3 > 0) };
        self.predicts.map_or(vec![], |right| answer.iter().filter_map(|&t| say(t, right)).collect())
    }

    /// What the model has read before it emits.
    fn context(&self) -> Vec<TokenId> {
        if self.prompt.is_empty() {
            vec![BOS]
        } else {
            self.prompt.clone()
        }
    }

    /// What it has to emit.
    fn answer(&self) -> Vec<TokenId> {
        let mut tokens = self.context();
        let (before, mut v) = (tokens.len(), Verifier::new(V));
        while tokens.len() < before + self.emit {
            let logits = logits_after(&tokens, self.lean);
            tokens.push(v.sample_row(Row::Dense(&logits), &self.params, tokens.len() as u64).unwrap());
            if self.stop.contains(&tokens[tokens.len() - 1]) {
                break;
            }
        }
        tokens.split_off(before)
    }
}

fn token(rng: &mut SplitMix64) -> TokenId {
    rng.below(V as u64) as TokenId
}

fn prompt(rng: &mut SplitMix64, stride: u32) -> Vec<TokenId> {
    let n = 1 + rng.below(90) as usize;
    let mut text: Vec<TokenId> = (0..n).map(|_| token(rng)).collect();
    match rng.below(7) {
        0 => vec![],
        1 => vec![text[0]],
        // One token over and over; a few of them.
        2 => vec![text[0]; n],
        3 => (0..n).map(|i| text[i % n.min(5)]).collect(),
        // What the model would say itself.
        4 => (0..n).map(|i| (text[0] + stride * i as u32) % V as u32).collect(),
        // A text, and a part of it once more.
        5 => {
            let from = rng.below(n as u64) as usize;
            text.extend_from_within(from..(from + 20).min(n));
            text
        }
        _ => text,
    }
}

/// A request that has a slot.
struct Stream<'a> {
    of: &'a Request,
    answer: &'a [TokenId],
    prediction: Vec<TokenId>,
    slot: Slot,
    /// Rows its slot has room for.
    positions: usize,
    /// What its model has read or reads next: `before` tokens, then those it emitted.
    tokens: Vec<TokenId>,
    before: usize,
    /// MTP drafts at hand.
    mtp: Vec<TokenId>,
    verifier: Verifier,
    /// Its hold on a drafter of the pool, and what that one has to be: a drafter of its own.
    lease: Option<(Lease, HybridDrafter)>,
}

impl<'a> Stream<'a> {
    /// `spare`: positions of its slot that it does not need.
    fn new(of: &'a Request, answer: &'a [TokenId], spare: usize) -> Self {
        let tokens = of.context();
        let (before, positions) = (tokens.len(), tokens.len() + of.emit + spare);
        let slot = Slot::of(&tokens, positions, of.lean);
        slot.check(&tokens);
        let prediction = of.prediction(answer);
        Stream { of, answer, prediction, slot, positions, tokens, before, mtp: vec![], verifier: Verifier::new(V), lease: None }
    }

    /// Tells `d`, which has read the prompt, the rest of what the drafter of this stream knows: what it
    /// predicts, and what it has emitted.
    fn tell(&self, d: &mut HybridDrafter) {
        d.predict(&self.prediction);
        d.extend(self.emitted());
    }

    /// What came of the prediction adds up, if its drafter was told it.
    fn check_prediction(&self, d: &HybridDrafter) -> u64 {
        let came = d.copies().trace().predicted();
        assert_eq!(came.accepted + came.rejected, self.prediction.len() as u64);
        assert!(came.accepted <= self.emitted().len() as u64);
        came.accepted
    }

    fn emitted(&self) -> &[TokenId] {
        &self.tokens[self.before..]
    }

    /// Tokens it may still emit.
    fn left(&self) -> usize {
        self.of.emit - self.emitted().len()
    }

    fn ended(&self) -> bool {
        self.emitted().len() == self.answer.len()
    }

    /// The most drafts the MTP drafter may make for its next window but one.
    fn most(&self) -> usize {
        self.of.mtp.map_or(0, |(most, _)| most.min(self.of.k).min(self.left().saturating_sub(2)))
    }

    /// Whether the padding of a window of `rows` rows would be written past the end of its slot.
    fn full(&self, rows: usize) -> bool {
        self.slot.position as usize + rows > self.positions
    }

    /// What it asks of a step. Where windows are padded, a stream whose slot is full is in a class of
    /// such streams, and none of those has a window of more than one row.
    fn ask(&self, cfg: &BatchConfig) -> Ask<'_> {
        let full = cfg.packing == Packing::Uniform && self.full(cfg.max_window_rows);
        let unless_full = |n| if full { 0 } else { n };
        Ask {
            lease: self.lease.as_ref().map(|l| l.0),
            class: 2 * self.of.class + u32::from(full),
            room: unless_full(self.of.k.min(self.left() - 1)),
            mtp: self.of.mtp.map(|_| MtpDrafts { tokens: &self.mtp, most: unless_full(self.most()) }),
        }
    }

    /// The MTP drafter of the device: `n` drafts behind the last token.
    fn make_mtp_drafts(&mut self, n: usize) {
        let mut rng = SplitMix64(mix(self.of.params.seed, self.tokens.len() as u64));
        let right = self.of.mtp.map_or(0, |(_, right)| right);
        let ahead = &self.answer[self.emitted().len()..];
        self.mtp = (0..n).map(|i| ahead.get(i).copied().filter(|_| rng.below(8) < right).unwrap_or_else(|| token(&mut rng))).collect();
    }

    /// One window through the trunk, verification and rollback. Rows that are not `live` write like
    /// any other, and give no logits.
    fn run(&mut self, tree: &DraftTree, live: u64) -> Outcome {
        let (mut window, mut logits) = (SpkTreeWindow::zeroed(), vec![]);
        assert_eq!(tree.token(0), self.slot.root);
        tree.fill_window(live, &mut window);
        self.slot.trunk(&window, &mut logits);
        let state = StepState { position: self.slot.position, ring_base: self.slot.ring_base, ring_entries: RING, checkpoint_grid: GRID };
        let input = VerifyInput { params: self.of.params, rule: Rule::Equality, stop_ids: &self.of.stop, max_emit: self.left(), live: window.live, state };
        let outcome = self.verifier.verify(tree, &DenseRows { data: &logits, vocab: V }, &input).unwrap();
        self.slot.commit(&outcome);
        self.tokens.extend(outcome.emitted());
        self.slot.check(&self.tokens);
        assert!(self.answer.starts_with(self.emitted()), "{:?}\nemits {:?}\nand not {:?}", self.of, self.emitted(), self.answer);
        outcome
    }

    /// How many of the MTP drafts at hand were `emitted`, and whether one was refused.
    fn became_of_mtp(&self, emitted: &[TokenId]) -> (usize, bool) {
        let right = self.mtp.iter().zip(emitted).take_while(|(a, b)| a == b).count();
        (right, right < self.mtp.len().min(emitted.len()))
    }
}

/// What the steps of a test held, so that it cannot pass without trying what it is about.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Seen {
    steps: usize,
    streams: usize,
    /// Drafts accepted by the source of their window, and the most in one.
    lookup: usize,
    mtp: usize,
    deepest: usize,
    /// Windows accepted along a branch.
    rescued: usize,
    /// Rows of padding, windows of slots without room for it, steps of more than one program.
    padding: usize,
    full: usize,
    parted: usize,
    /// Drafters taken from a stream, and streams that got one in the middle of their text.
    evicted: usize,
    readmitted: usize,
    /// Windows of streams that take a drafter and had none.
    bare: usize,
    /// Tokens copied from predictions, by streams when they ended.
    predicted: u64,
}

/// Serves `requests` on the streams of a batch, with `drafters` drafters among them that remember
/// `capacity` tokens each.
fn serve(requests: &[Request], cfg: BatchConfig, drafters: usize, capacity: usize, rng: &mut SplitMix64, seen: &mut Seen) {
    let answers: Vec<Vec<TokenId>> = requests.iter().map(Request::answer).collect();
    let hybrid = HybridConfig { lookup: LookupConfig { capacity, ..Default::default() }, ..Default::default() };
    let mut c = Coordinator::new(DrafterPool::new(drafters, hybrid).unwrap(), cfg).unwrap();
    let mut plan = Plan::new(cfg.streams);
    let mut waiting = requests.iter().zip(&answers);
    let mut running: Vec<Stream<'_>> = vec![];
    loop {
        while running.len() < cfg.streams && (running.is_empty() || rng.below(4) > 0) {
            let Some((of, answer)) = waiting.next() else { break };
            running.push(Stream::new(of, answer, rng.below(12) as usize));
            seen.streams += 1;
        }
        if running.is_empty() {
            assert_eq!(c.pool().held(), 0);
            return;
        }
        for i in 0..running.len() {
            if !running[i].of.lookup || running[i].lease.is_some() || rng.below(4) == 0 {
                continue;
            }
            if c.pool().held() == drafters {
                // Now and then a stream has to give its drafter to another.
                if rng.below(6) > 0 {
                    continue;
                }
                let lease = c.pool_mut().evict_idle().unwrap();
                running.iter_mut().find(|s| s.lease.as_ref().is_some_and(|l| l.0 == lease)).unwrap().lease = None;
                assert!(c.extend(lease, &[0]).is_err());
                seen.evicted += 1;
            }
            let s = &mut running[i];
            let mut own = HybridDrafter::new(hybrid).unwrap();
            own.begin(&s.of.prompt);
            s.tell(&mut own);
            seen.readmitted += usize::from(!s.emitted().is_empty());
            let lease = c.pool_mut().admit(&s.of.prompt).unwrap();
            s.tell(c.pool_mut().get_mut(lease).unwrap());
            s.lease = Some((lease, own));
        }

        // The streams of the step, in any order: some wait for the next one.
        let mut asking: Vec<usize> = (0..running.len()).filter(|_| rng.below(8) > 0).collect();
        let first = rng.below(asking.len().max(1) as u64) as usize;
        asking.rotate_left(first);
        let asks: Vec<Ask<'_>> = asking.iter().map(|&i| running[i].ask(&cfg)).collect();
        c.plan(&asks, &mut plan).unwrap();
        assert_eq!(plan.programs().iter().map(|p| plan.entries(p).len()).sum::<usize>(), asks.len());
        seen.steps += 1;
        seen.parted += usize::from(plan.programs().len() > 1);
        for p in plan.programs() {
            // What a backend refuses.
            let windows = plan.entries(p).iter().map(|e| if cfg.packing == Packing::Uniform { 1 + p.k } else { 1 + e.window.drafts });
            assert_eq!(windows.clone().sum::<usize>(), p.rows);
            assert!(windows.max().unwrap() <= cfg.max_window_rows && p.rows <= cfg.max_rows && plan.entries(p).len() <= cfg.max_entries);
            for e in plan.entries(p) {
                let (s, w, copies) = (&mut running[asking[e.ask]], &e.window, e.copies());
                let ask = s.ask(&cfg);
                assert!(w.drafts <= ask.room && (p.class, p.mtp.is_some()) == (ask.class, ask.mtp.is_some()));
                if let Some((lease, own)) = &mut s.lease {
                    let d = c.pool().get(*lease).unwrap();
                    assert_eq!(d.copies().offered(), own.offer());
                    assert_eq!(d.copies().acceptance(), own.copies().acceptance());
                    assert!((0..7).all(|i| d.mtp_acceptance(i) == own.mtp_acceptance(i)));
                    assert!(!copies || own.offer().iter().any(|o| o.source == w.source && o.tokens == w.tokens));
                }
                assert!(if copies { s.lease.is_some() } else { w.tokens[..w.drafts] == s.mtp[..w.drafts] });

                // Padding holds the right tokens: only that its rows are not live keeps them from being taken.
                let rows = if cfg.packing == Packing::Uniform { 1 + p.k } else { 1 + w.drafts };
                let mut drafts = w.tokens[..w.drafts].to_vec();
                drafts.extend((1 + w.drafts..rows).map(|row| s.answer.get(s.emitted().len() + row - 1).copied().unwrap_or(0)));
                seen.padding += rows - 1 - w.drafts;
                seen.full += usize::from(s.full(cfg.max_window_rows));
                seen.bare += usize::from(s.of.lookup && s.lease.is_none());

                let outcome = s.run(&DraftTree::chain(s.slot.root, &drafts).unwrap(), (2 << w.drafts) - 1);
                let (right, refused) = s.became_of_mtp(outcome.emitted());
                if let Some((lease, own)) = &mut s.lease {
                    c.extend(*lease, outcome.emitted()).unwrap();
                    own.extend(outcome.emitted());
                    if !copies && !s.mtp.is_empty() {
                        own.observe_mtp(right, refused);
                    }
                }
                *(if copies { &mut seen.lookup } else { &mut seen.mtp }) += outcome.accepted();
                seen.deepest = seen.deepest.max(outcome.accepted());
                s.make_mtp_drafts(p.mtp.unwrap_or(0));
            }
        }
        for s in running.iter_mut().filter(|s| s.ended()) {
            if let Some((lease, own)) = s.lease.take() {
                let trace = c.pool().get(lease).unwrap().copies().trace();
                assert_eq!(trace.predicted(), own.copies().trace().predicted());
                seen.predicted += s.check_prediction(&own);
                c.pool_mut().release(lease).unwrap();
            }
        }
        running.retain(|s| !s.ended());
    }
}

/// Serves `of` with a backend to itself, in windows of `shape` and of up to `max_window_rows` rows.
fn alone(of: &Request, shape: Shape, max_window_rows: usize, seen: &mut Seen) {
    let answer = of.answer();
    let mut s = Stream::new(of, &answer, 0);
    let lookup = LookupConfig { capacity: 64, ..Default::default() };
    let mut d = HybridDrafter::new(HybridConfig { lookup, shape, ..Default::default() }).unwrap();
    d.begin(&of.prompt);
    s.tell(&mut d);
    seen.streams += 1;
    while !s.ended() {
        let (root, room) = (s.slot.root, max_window_rows.min(1 + of.k).min(s.left()) - 1);
        s.mtp.truncate(room);
        let beside = of.mtp.map(|_| MtpDrafts { tokens: &s.mtp, most: s.most().min(max_window_rows - 1) });
        let mut tree = DraftTree::new(root);
        let mut out = [0; 7];
        let host = if shape == Shape::Tree { d.propose_tree(beside, room, &mut tree) } else { d.propose_chain(beside, &mut out[..room]) };
        if shape != Shape::Tree || host == 0 {
            tree = DraftTree::chain(root, if host > 0 { &out[..host] } else { &s.mtp }).unwrap();
        }
        assert!(tree.drafts() <= room);

        let live = tree.all_rows();
        let outcome = s.run(&tree, live);
        if host == 0 && !s.mtp.is_empty() {
            let (right, refused) = s.became_of_mtp(outcome.emitted());
            d.observe_mtp(right, refused);
        }
        d.extend(outcome.emitted());
        let most = s.most().min(max_window_rows - 1);
        s.make_mtp_drafts(if host > 0 { d.mtp_on_demand(most) } else { d.mtp_drafts(most) });

        seen.steps += 1;
        *(if host > 0 { &mut seen.lookup } else { &mut seen.mtp }) += outcome.accepted();
        seen.deepest = seen.deepest.max(outcome.accepted());
        seen.rescued += usize::from(!outcome.rollback.moves().is_empty());
    }
    seen.predicted += s.check_prediction(&d);
}

/// The cases that are easiest to get wrong: each greedy and drawn, copying itself and not.
fn edge_cases() -> Vec<Request> {
    let prompts = [vec![], vec![7], vec![7; 2], vec![7; 70], [1, 2].repeat(20), (0..70).map(|i| i % V as u32).collect()];
    let mut cases = vec![];
    for (i, prompt) in prompts.iter().enumerate() {
        for (j, by) in [0.0, 20.0].into_iter().enumerate() {
            let sampled = |draw| SamplingParams { draw, ..SamplingParams::sampled(0.9, (i * j) as u64) };
            for (params, emit) in
                [(SamplingParams::greedy(), 40), (sampled(Draw::InverseCdf), 40), (sampled(Draw::GumbelMax), 40), (SamplingParams::greedy(), 1 + j)]
            {
                let lean = Lean { stride: 1, by };
                let mtp = [None, Some((2, 5))][(i + j) % 2];
                let predicts = [None, Some(7), Some(8)][cases.len() % 3];
                cases.push(Request { prompt: prompt.clone(), params, lean, emit, stop: vec![], k: 7, lookup: true, predicts, mtp, class: 0 });
            }
        }
    }
    cases
}

/// A batch nobody has thought of, serving such requests.
fn random_batch(rng: &mut SplitMix64, seen: &mut Seen) {
    let mut one_of = |of: &[usize]| of[rng.below(of.len() as u64) as usize];
    let streams = one_of(&[1, 2, 4, 8, 16]);
    let policies =
        [(Packing::Uniform, Depth::Searched), (Packing::Uniform, Depth::Priced), (Packing::Uniform, Depth::Full), (Packing::Ragged, Depth::Searched)];
    let (packing, depth) = policies[one_of(&[0, 0, 1, 2, 3, 3])];
    let cfg = BatchConfig {
        packing,
        depth,
        max_entries: one_of(&[1, 3, 8, 16]),
        max_rows: one_of(&[8, 13, 24, 24, 128]),
        max_window_rows: one_of(&[1, 2, 3, 4, 8, 8, 8]),
        // With the last of them it is cheap to run a program for every stream.
        costs: [BatchCosts::of(&StepModel::REFERENCE, Head::Screen), BatchCosts::device(), BatchCosts::measured(), BatchCosts::line(0.0, 1.0)]
            [one_of(&[0, 1, 2, 3])],
        ..BatchConfig::new(streams)
    };
    let (drafters, capacity) = (one_of(&[1, 2, 16]).min(streams), one_of(&[64, 1024]));
    let requests: Vec<Request> = (0..streams + 6).map(|_| Request::any(rng)).collect();
    serve(&requests, cfg, drafters, capacity, rng, seen);
}

#[test]
fn a_stream_of_a_batch_emits_what_it_would_alone() {
    let (mut rng, mut seen) = (SplitMix64(41), Seen::default());
    (0..600).for_each(|_| random_batch(&mut rng, &mut seen));
    assert!(seen.streams > 7_000 && seen.lookup > 12_000 && seen.mtp > 12_000 && seen.deepest == 7, "{seen:?}");
    assert!(seen.padding > 3_000 && seen.full > 1_500 && seen.parted > 15_000, "{seen:?}");
    assert!(seen.evicted > 3_000 && seen.readmitted > 3_000 && seen.bare > 15_000 && seen.predicted > 12_000, "{seen:?}");
}

#[test]
fn no_bound_of_a_backend_changes_a_token() {
    let cases = edge_cases();
    let mut rng = SplitMix64(42);
    for packing in [Packing::Uniform, Packing::Ragged] {
        for max_window_rows in 1..=8 {
            let mut seen = Seen::default();
            for (max_entries, max_rows) in [(1, 24), (5, 8), (16, 24)] {
                let cfg = BatchConfig { packing, max_entries, max_rows, max_window_rows, ..BatchConfig::new(16) };
                serve(&cases, cfg, 16, 64, &mut rng, &mut seen);
            }
            let at = format!("{packing:?}, {max_window_rows} rows: {seen:?}");
            assert_eq!((seen.streams, seen.deepest), (3 * cases.len(), max_window_rows - 1), "{at}");
            assert!(max_window_rows == 1 || (seen.lookup > 400 && seen.mtp > 200), "{at}");
            assert_eq!(seen.padding > 0, packing == Packing::Uniform && max_window_rows > 1, "{at}");
            assert!(max_window_rows < 3 || seen.full > 0, "{at}");
        }
    }
}

#[test]
fn a_batch_is_served_the_same_way_twice() {
    let once = |seed| {
        let (mut rng, mut seen) = (SplitMix64(seed), Seen::default());
        random_batch(&mut rng, &mut seen);
        (seen, rng.next_u64())
    };
    (0..60).for_each(|seed| assert_eq!(once(seed), once(seed)));
}

#[test]
fn windows_of_every_shape_emit_what_single_rows_do() {
    let mut rng = SplitMix64(43);
    let mut requests = edge_cases();
    requests.extend((0..200).map(|_| Request::any(&mut rng)));
    let mut predicted = None;
    for shape in [Shape::Chain, Shape::Joined, Shape::Tree] {
        for max_window_rows in 1..=8 {
            let mut seen = Seen::default();
            requests.iter().for_each(|r| alone(r, shape, max_window_rows, &mut seen));
            let at = format!("{shape:?}, {max_window_rows} rows: {seen:?}");
            assert_eq!(seen.deepest, max_window_rows - 1, "{at}");
            assert!(max_window_rows == 1 || (seen.lookup > 500 && seen.mtp > 500), "{at}");
            assert_eq!(seen.rescued > 0, shape == Shape::Tree && max_window_rows > 2, "{at}");
            // What came of the predictions is a matter of the tokens, not of the windows.
            assert!(seen.predicted > 1_000 && seen.predicted == *predicted.get_or_insert(seen.predicted), "{at}");
        }
    }
}

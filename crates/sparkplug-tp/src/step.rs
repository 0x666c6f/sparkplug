//! The decode step of the tiny fixture, executed: on one rank, or on one rank of two under the
//! plan of [`crate::rankview`], with the partial sums meeting in [`Collectives`].
//!
//! [`crate::rankops`] compares the operations that a rank view cuts one by one, on synthetic
//! weights. This is the whole graph on the weights the engine's tests run: prefill, window,
//! verification, rollback, the drafter and its KV layer, in the arithmetic of the engine's
//! reference backend — its roundings and the order of its FP32 additions included.
//! `tests/fixture_step.rs` holds it to values recorded from the engine, and holds two ranks to one.
//!
//! What a comparison of TP = 2 with TP = 1 can promise depends on how TP = 1 adds, so there are two
//! kinds of single rank ([`Sums`]):
//!
//! - **as built**: every sum over all columns in one go, as the engine's kernels form it today;
//! - **rank-root**: every sum that the plan cuts formed as (rank 0's part) + (rank 1's part). Two
//!   ranks compute exactly that, so they reproduce this one bit for bit.
//!
//! The two differ in the last bits of FP32 sums, and on the fixture one sum in some 80,000 then lands
//! on another BF16 value. What must not differ is where a value is rounded: with the exchanges of
//! [`Exchanges::AsWritten`], which carry one sum for the update of a latent MoE, a rank cannot round
//! `latent_up` as the engine does, and most generations of the fixture end in other tokens. With
//! those of [`Exchanges::AsRun`] none does.
//!
//! A rank computes with [`Fixture::rank_view`], where the other rank's weights are NaN, and leaves
//! NaN in every value it does not compute. A value that should have been exchanged and was not,
//! or a weight outside the view, therefore ends in a wrong token and not in a small difference.
//!
//! **Two ranks stay in step, or say that they do not.** Much of a step both ranks compute, each for itself:
//! the input of every part that is cut, the KV rows, what the indexer and the router pick. ADR-009 relies on
//! the same bits in both. So a rank folds all that its part of a sum is computed from into its witness
//! ([`crate::seal`]), in front of the first message that rests on it, and refuses a message whose sender had
//! other bits. A partial sum over other experts, or for another prompt, is therefore never added. Two things
//! stay unseen: what a rank makes of that with its own half of the weights, and, without a drafter, a token
//! that the leader itself picks wrongly. That one is given out before the next message.
//!
//! **A request outlives the follower** (ADR-009 "Fallback to TP = 1"). A pass changes the request at its
//! very end, so one that fails has given nothing out. The leader then takes the newest state of
//! [`crate::mirror`], replays the tokens since with all weights, runs the pass that failed again and
//! goes on as one rank. If the two have parted, nobody knows which of them had it right. But they agreed on
//! that state, and the leader makes all that came after it again. `tests/fixture_fallback.rs` cuts the link in
//! front of every message of a generation, and has the ranks part behind every exchange.
use crate::collective::{channel, channels, Collectives, Op, BANKS};
use crate::fixture::{size::*, Drafter, Dsa, Expert, Fixture, Gdp, Grouped, Moe};
use crate::mirror::{self, Checkpoint, Mirror, GRID};
use crate::rankops::{half, merge_candidates, pack_candidates, rms_norm, top_candidates, unpack_candidates, Matrix};
use crate::rankview::{Exchanges, Head, Plan, Site, StepShape, CANDIDATES};
use crate::scalar::{bf16, fp16, fp8_row, relu2_bf16, relu2_f32, sigmoid, silu, softplus, wht64};
use crate::seal::{self, bits};
use crate::transport::Transport;
use crate::TpError;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

/// The most rows one pass carries: what the mailboxes are sized for. A longer prompt goes in windows.
pub const MAX_ROWS: usize = 16;
/// The most draft steps of one pass.
pub const MAX_DRAFTS: usize = 2;

/// The candidates a rank sends of each row of a head.
const BEST: usize = CANDIDATES as usize;
/// The scale of the clamp in the feed-forward activations.
const CLAMP: f32 = 16.0;
/// The weights of a token's routed experts add up to this.
const ROUTED_SCALE: f32 = 2.0;
/// The signs of the W25 experts' rotation (`W25_SIGN_MASK`).
const SIGN_MASK: u64 = 0x8777_7888_7888_7888;

/// How a single rank forms the sums that a rank view cuts by columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sums {
    /// Over all columns in one go: the engine today.
    AsBuilt,
    /// (rank 0's part) + (rank 1's part), as two ranks have to.
    RankRoot,
}

/// When a rank waits for its peer's half of a sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// At once, in the launch order of TP = 1.
    Blocking,
    /// When it needs the sum: in a block with a latent MoE the mixer's sum travels while the routed
    /// experts run, and the latent sum while the shared expert does ([`crate::overlap`]).
    Overlapped,
}

/// Where the parts of a cut sum come from.
enum Mode<'t> {
    One(Sums),
    Rank(Box<Paired<'t>>),
}

/// What a rank of two has of the other.
struct Paired<'t> {
    rank: usize,
    transport: &'t dyn Transport,
    exchange: Collectives<'t>,
    mirror: Mirror<'t>,
    /// The longest wait for the peer.
    timeout: Duration,
}

/// The columns a partial sum runs over.
#[derive(Debug, Clone, Copy)]
enum Share {
    All,
    Half(usize),
}

impl Share {
    fn of(self, n: usize) -> Range<usize> {
        match self {
            Share::All => 0..n,
            Share::Half(rank) => half(rank, n),
        }
    }
}

/// What an observer is shown ([`Decoder::observe`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shown {
    /// The outcome of an exchange point of the plan: a sum in FP32, before anything rounds it, or
    /// the best candidates.
    Point(usize),
    /// The normed last hidden state of every row.
    Hidden,
    /// The full head's logits of the rows that are sampled; NaN for the other rank's tokens.
    Logits,
    /// The draft head's logits; NaN for the other rank's rows.
    DraftLogits,
}

/// The exchange points of the graph, by what they carry.
struct Points {
    mixer: [usize; 2],
    mlp: usize,
    latent: usize,
    update: usize,
    head: usize,
    /// Of each draft step: `eagle`, mixer, latent, update, candidates.
    draft: [[usize; 5]; MAX_DRAFTS],
}

/// The graph with every draft step present. A shorter one uses its first points.
const FULL_GRAPH: StepShape = StepShape { name: "fixture", slots: 1, drafts: MAX_DRAFTS as u32, head: Head::Full, context: 0 };

impl Points {
    fn of(plan: &Plan) -> Points {
        let points = plan.exchange_points(&FULL_GRAPH);
        let find = |site: Site, draft: Option<u32>| {
            let mut found = points.iter().filter(|p| p.site == site && p.draft == draft);
            let point = found.next().unwrap_or_else(|| panic!("the plan has no {site:?} exchange"));
            assert!(found.next().is_none(), "the plan has two {site:?} exchanges");
            point.point
        };
        const DRAFT: [Site; 5] = [Site::Eagle, Site::DraftMixer, Site::DraftLatent, Site::DraftUpdate, Site::DraftCandidates];
        Points {
            mixer: [find(Site::GdpMixer, None), find(Site::DsaMixer, None)],
            mlp: find(Site::MlpUpdate, None),
            latent: find(Site::MoeLatent, None),
            update: find(Site::MoeUpdate, None),
            head: find(Site::HeadCandidates, None),
            draft: [0, 1].map(|d| DRAFT.map(|site| find(site, Some(d)))),
        }
    }
}

/// The values each exchange point carries at most: a row for each of [`MAX_ROWS`] where the plan has
/// one for each token of the window.
fn capacities(plan: &Plan) -> Vec<usize> {
    let rows = |rows: u32| if rows == FULL_GRAPH.rows() { MAX_ROWS } else { 1 };
    plan.exchange_points(&FULL_GRAPH).iter().map(|p| p.width as usize * rows(p.rows)).collect()
}

/// The mailboxes a transport needs for [`Decoder::rank`], per direction: the most values each carries,
/// its seal included. The last [`mirror::REGIONS`] are those of the mirror. On a link of two rails they
/// belong on the one that does not carry the exchanges.
pub fn mailboxes(plan: &Plan) -> Vec<usize> {
    let capacities = capacities(plan);
    let mut mailboxes = vec![0; channels(capacities.len())];
    for (point, &capacity) in capacities.iter().enumerate() {
        (0..BANKS).for_each(|bank| mailboxes[channel(point, bank)] = capacity + seal::WORDS);
    }
    mailboxes.extend([mirror::MESSAGE; mirror::REGIONS]);
    mailboxes
}

/// The recurrent state of the GDP mixer. A rank keeps its heads' half; the rest is NaN.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpState {
    /// `[heads, value_dim, key_dim]`.
    pub s: Vec<f32>,
    /// The last three inputs of every convolution channel.
    pub conv: Vec<f32>,
}

impl GdpState {
    /// In front of the first token, for the rank that computes `heads`.
    pub(crate) fn new(heads: &Range<usize>) -> GdpState {
        let zero = |head: usize| if heads.contains(&head) { 0.0 } else { f32::NAN };
        GdpState {
            s: (0..GDP_HEADS * DV * DK).map(|i| zero(i / (DV * DK))).collect(),
            conv: (0..CHANNELS * (CONV - 1)).map(|i| zero(GdpState::head_of(i / (CONV - 1)))).collect(),
        }
    }

    /// The head that a convolution channel belongs to: the queries, the keys and the values lie head by head.
    pub fn head_of(channel: usize) -> usize {
        match channel {
            c if c < GDP_Q => c / DK,
            c if c < GDP_Q + GDP_K => (c - GDP_Q) / (NH * DK),
            c => (c - GDP_Q - GDP_K) / (NH * DV),
        }
    }
}

/// One position of a KV layer, as its FP8 codes read back. Both ranks hold all of it.
#[derive(Debug, Clone, PartialEq)]
pub struct KvRow {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    /// The key the sparse indexer scores.
    pub index: Vec<f32>,
}

/// What a request leaves behind between passes.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Tokens that the state covers.
    pub position: usize,
    pub gdp: GdpState,
    /// The attention layer of the trunk, then the drafter's.
    pub kv: [Vec<KvRow>; 2],
}

/// What a generation produced.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Generated {
    pub tokens: Vec<u32>,
    /// Decode steps after the first token.
    pub steps: usize,
    /// Drafts that were verified, and those of them that were accepted.
    pub drafted: usize,
    pub accepted: usize,
}

/// How the leader left TP = 2 in the middle of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fallback {
    pub cause: TpError,
    /// Tokens the state covered in front of the pass that failed.
    pub position: usize,
    /// Tokens of the state it was rebuilt from: a multiple of [`GRID`]. Those between the two were replayed.
    pub restored: usize,
    /// KV rows of the trunk, and of the drafter, that the replay wrote otherwise than they were. None if
    /// the leader had them right and goes on in the order of two ranks; as built, a sum may round to
    /// another BF16 value.
    pub changed: [usize; 2],
}

/// A request between two passes. No fault takes anything of it.
struct Request {
    /// The prompt and the tokens given out behind it.
    text: Vec<u32>,
    /// Tokens of the prompt.
    prompt: usize,
    max_new: usize,
    /// The most drafts per step.
    k: usize,
    /// Those of the next step.
    drafts: Vec<u32>,
    /// The counts so far; the tokens go in at the end.
    out: Generated,
}

impl Request {
    /// Tokens still to give.
    fn left(&self) -> usize {
        self.prompt + self.max_new - self.text.len()
    }
}

/// What attention needs of rows whose KV rows are in place.
struct Queries {
    /// Queries of the heads this rank computes.
    q: Vec<f32>,
    index_q: Vec<f32>,
    head_weights: Vec<f32>,
}

type Observer<'t> = Box<dyn FnMut(Shown, &mut [f32]) + Send + 't>;
type Rewrite<'t> = Box<dyn FnMut(usize, u32) -> u32 + Send + 't>;

/// The model with the state of one request, on one rank or as one of two.
pub struct Decoder<'t> {
    /// What this rank reads of the weights.
    weights: Arc<Fixture>,
    /// All of them. Both ranks hold the whole artifact, so the leader can go on alone.
    whole: Arc<Fixture>,
    mode: Mode<'t>,
    /// How the leader adds once it is alone.
    alone: Sums,
    fallback: Option<Fallback>,
    schedule: Schedule,
    exchanges: Exchanges,
    points: Points,
    /// The parts of the sums between [`Decoder::post`] and [`Decoder::wait`].
    held: Vec<Option<Vec<f32>>>,
    state: State,
    /// The recurrent state after each row of the last pass: what a rejected draft rolls back to.
    ring: Vec<GdpState>,
    observer: Option<Observer<'t>>,
    rewrite: Option<Rewrite<'t>>,
}

impl<'t> Decoder<'t> {
    /// TP = 1.
    pub fn one(weights: &Arc<Fixture>, plan: &Plan, sums: Sums) -> Decoder<'t> {
        Decoder::new(weights.clone(), plan, Mode::One(sums))
    }

    /// Rank `transport.rank()` of two, with its view of `weights` alone. `transport` has the
    /// [`mailboxes`] of `plan`; a wait for the peer ends after `timeout`.
    ///
    /// If the peer is lost, rank 0 finishes the request alone, with all of `weights`, and stays at
    /// TP = 1: [`Decoder::fallback`] says so. TP = 2 comes back between two requests, with a new
    /// transport and a new decoder on both ranks.
    pub fn rank(weights: &Arc<Fixture>, plan: &Plan, transport: &'t dyn Transport, timeout: Duration) -> Result<Decoder<'t>, TpError> {
        let exchange = Collectives::sealed(transport, &capacities(plan))?;
        let mirror = Mirror::new(transport, mailboxes(plan).len() - mirror::REGIONS);
        let rank = exchange.rank();
        let paired = Paired { rank, transport, exchange, mirror, timeout };
        let mut decoder = Decoder::new(weights.clone(), plan, Mode::Rank(Box::new(paired)));
        decoder.weights = Arc::new(weights.rank_view(plan, rank));
        Ok(decoder)
    }

    fn new(weights: Arc<Fixture>, plan: &Plan, mode: Mode<'t>) -> Decoder<'t> {
        let state = State { position: 0, gdp: GdpState { s: Vec::new(), conv: Vec::new() }, kv: [Vec::new(), Vec::new()] };
        let held = vec![None; plan.exchange_points(&FULL_GRAPH).len()];
        Decoder {
            whole: weights.clone(),
            weights,
            mode,
            alone: Sums::AsBuilt,
            fallback: None,
            schedule: Schedule::Blocking,
            exchanges: plan.exchanges,
            points: Points::of(plan),
            held,
            state,
            ring: Vec::new(),
            observer: None,
            rewrite: None,
        }
    }

    pub fn with_schedule(mut self, schedule: Schedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// How the leader adds after a fallback: as built, unless this says otherwise. In rank-root order
    /// it goes on with the very bits of two ranks.
    pub fn with_sums_alone(mut self, sums: Sums) -> Self {
        self.alone = sums;
        self
    }

    /// Shows `observer` every value of [`Shown`] as it is formed. The decoder goes on with what the
    /// observer leaves there, so a test can feed two decoders the same inputs all the way.
    pub fn observe(&mut self, observer: impl FnMut(Shown, &mut [f32]) + Send + 't) {
        self.observer = Some(Box::new(observer));
    }

    /// Puts `rewrite(index, draft)` in the place of every draft, where `index` is the draft's in the
    /// prompt and the tokens after it. The drafter of the fixture is as random as its weights and
    /// almost never right; this decides how many drafts a window accepts. Both ranks need the same.
    pub fn rewrite_drafts(&mut self, rewrite: impl FnMut(usize, u32) -> u32 + Send + 't) {
        self.rewrite = Some(Box::new(rewrite));
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    /// How this rank left TP = 2, if it has.
    pub fn fallback(&self) -> Option<&Fallback> {
        self.fallback.as_ref()
    }

    /// Runs `prompt` and `max_new` tokens after it at temperature 0, with up to `k` drafts per step
    /// (0: no drafter). It never stops early: the end-of-sequence token is one like the others.
    ///
    /// On rank 0 the loss of the peer is no error: see [`Decoder::rank`].
    pub fn generate(&mut self, prompt: &[u32], max_new: usize, k: usize) -> Result<Generated, TpError> {
        if k > MAX_DRAFTS {
            return Err(TpError::Unavailable(format!("the tiny TP fixture supports at most {MAX_DRAFTS} drafts, asked for {k}")));
        }
        assert!(!prompt.is_empty() && max_new > 0);
        self.reset();
        // Two ranks with another number of drafts would wait for messages that never come.
        self.agree([prompt.len(), max_new, k].map(|n| n as u32));
        let mut request = Request { text: prompt.to_vec(), prompt: prompt.len(), max_new, k, drafts: Vec::new(), out: Generated::default() };
        while request.left() > 0 {
            let at = self.state.position;
            if let Err(cause) = self.pass(&mut request) {
                self.fall_back(&request, at, cause)?;
            }
        }
        request.out.tokens = request.text.split_off(request.prompt);
        Ok(request.out)
    }

    /// The next pass of `request`: a window of its prompt, or its last token with the drafts behind it.
    /// It changes the request at its very end or not at all, so a pass that failed can be run again.
    fn pass(&mut self, request: &mut Request) -> Result<(), TpError> {
        let at = self.state.position;
        let known = request.text.len() - at;
        if known > MAX_ROWS {
            return self.absorb(&request.text, at + MAX_ROWS, request.k);
        }
        let left = request.left();
        let mut window = request.text[at..].to_vec();
        window.extend(request.drafts.iter().take(left - 1));
        let hidden = self.trunk(&window)?;
        // Rows in front of the last known token have their next one in the text.
        let first = known - 1;
        let sampled = self.sample(&hidden[first * D..])?;
        // A draft stands if every one before it does and the trunk samples it.
        let accepted = window[known..].iter().zip(&sampled).take_while(|(draft, token)| draft == token).count();
        let next = [&request.text[at + 1..], &sampled].concat();
        let fed = if request.k > 0 { Some(self.feed_drafter(0, &next, &hidden, at)?) } else { None };
        self.commit(first + accepted)?;
        // Drafts worth making: this pass gives at least one of the tokens that are left, and the next
        // window's last row is never a draft that could still count.
        let worth = left.saturating_sub(2).min(request.k);
        let drafts = match fed {
            Some((fused, queries)) if worth > 0 => self.drafts(worth, &fused, &queries, first..window.len(), at, first + accepted)?,
            _ => Vec::new(),
        };
        request.out.steps += (at >= request.prompt) as usize;
        request.out.drafted += window.len() - known;
        request.out.accepted += accepted;
        request.text.extend(&sampled[..=accepted]);
        request.drafts = drafts;
        Ok(())
    }

    /// A pass over the tokens of `text` from the state's position to `end`, in front of others: each has
    /// its next one there, and nothing is sampled.
    fn absorb(&mut self, text: &[u32], end: usize, k: usize) -> Result<(), TpError> {
        let at = self.state.position;
        let hidden = self.trunk(&text[at..end])?;
        if k > 0 {
            // In front of the mirror, whose witness then stands for the drafter's KV rows too.
            self.feed_drafter(0, &text[at + 1..=end], &hidden, at)?;
        }
        self.commit(end - at - 1)
    }

    /// The pass from position `at` on failed with `cause`. The leader brings the state back to `at` and is
    /// one rank from here on; the follower, which has half a state, ends.
    fn fall_back(&mut self, request: &Request, at: usize, cause: TpError) -> Result<(), TpError> {
        let Mode::Rank(paired) = &self.mode else { return Err(cause) };
        // Sticky, on both ranks: whoever still waits stops, and nothing is sent any more.
        paired.transport.abort();
        if paired.rank != 0 {
            return Err(cause);
        }
        let Checkpoint { tokens: restored, gdp } = paired.mirror.newest(at);
        self.mode = Mode::One(self.alone);
        self.weights = self.whole.clone();
        // Sums whose other half never came.
        self.held.fill(None);
        self.state.gdp = gdp;
        self.state.position = restored;
        // The KV rows since are all here, but are made again with the recurrent state. If the ranks have
        // parted, the leader's may be the wrong ones. And it does not always learn that they have: the follower
        // may have seen it first, and gone.
        let before = self.state.kv.clone();
        while self.state.position < at {
            self.absorb(&request.text, at.min(self.state.position + MAX_ROWS), request.k)?;
        }
        let changed = [0, 1].map(|layer| self.state.kv[layer].iter().zip(&before[layer]).skip(restored).filter(|(row, before)| row != before).count());
        self.fallback = Some(Fallback { cause, position: at, restored, changed });
        Ok(())
    }

    /// Teacher forcing: runs the given `tokens` whatever the head says, and returns what it says behind
    /// each token from number `from` on. Two decoders stay comparable this way, position by position,
    /// where one other token would send [`Decoder::generate`] down another text.
    ///
    /// It does not fall back: a rank that cannot go on says why, and ends the wait of its peer.
    pub fn replay(&mut self, tokens: &[u32], from: usize) -> Result<Vec<u32>, TpError> {
        let said = self.force(tokens, from);
        if let (Err(_), Mode::Rank(paired)) = (&said, &self.mode) {
            paired.transport.abort();
        }
        said
    }

    fn force(&mut self, tokens: &[u32], from: usize) -> Result<Vec<u32>, TpError> {
        self.reset();
        let mut said = Vec::new();
        for window in tokens.chunks(MAX_ROWS) {
            let hidden = self.trunk(window)?;
            let first = from.saturating_sub(self.state.position).min(window.len());
            if first < window.len() {
                said.extend(self.sample(&hidden[first * D..])?);
            }
            self.commit(window.len() - 1)?;
        }
        Ok(said)
    }

    fn reset(&mut self) {
        self.state = State { position: 0, gdp: GdpState::new(&self.mine(GDP_HEADS)), kv: [Vec::new(), Vec::new()] };
        if let Mode::Rank(paired) = &mut self.mode {
            paired.mirror.begin();
        }
    }

    /// Keeps the rows of the last pass up to `row`: moves on to the state behind it. If they reach a grid
    /// point, the state there goes to the mirror, ahead of the drafts.
    fn commit(&mut self, row: usize) -> Result<(), TpError> {
        let at = self.state.position;
        self.state.gdp = self.ring[row].clone();
        self.state.position += row + 1;
        let point = self.state.position / GRID * GRID;
        match &mut self.mode {
            Mode::Rank(paired) if point > at => paired.mirror.record(point, &self.ring[point - at - 1], paired.exchange.witness()),
            _ => Ok(()),
        }
    }

    /// The token after each row of `hidden`: the highest logit of the full head (K13, K14).
    fn sample(&mut self, hidden: &[f32]) -> Result<Vec<u32>, TpError> {
        let w = self.weights.clone();
        let mut logits = self.logits(&w.head, hidden);
        self.show(Shown::Logits, &mut logits);
        self.best(self.points.head, &logits, VOCAB)
    }

    /// The two blocks over the tokens `ids` from the state's position on. Returns the normed last
    /// hidden state of every row; [`Decoder::commit`] decides which rows count.
    fn trunk(&mut self, ids: &[u32]) -> Result<Vec<f32>, TpError> {
        let w = self.weights.clone();
        let at = self.state.position;
        if let Mode::Rank(paired) = &mut self.mode {
            paired.mirror.collect(at + ids.len(), paired.timeout)?;
        }
        let [first, second] = &w.residual;
        let mut wide = Wide::new(&w.embed, ids);
        // Block 0: the GDP mixer and a dense MLP.
        let x = wide.read(first.mixer_logits.row(0), &first.mixer_norm.values);
        let out = self.gdp(&x);
        let mixer = self.cut(|share| columns(&w.gdp.o_proj, &out, share));
        let mixer = self.sum(self.points.mixer[0], mixer)?;
        wide.write(&first.mixer_logits, &round(mixer));
        let x = wide.read(first.ffn_logits.row(0), &first.ffn_norm.values);
        let hidden = self.hidden(&w.mlp.w1, &x);
        let update = self.cut(|share| columns(&w.mlp.w2, &hidden, share));
        let update = self.sum(self.points.mlp, update)?;
        wide.write(&first.ffn_logits, &round(update));
        // Block 1: attention and a latent MoE, whose experts read the streams in front of the mixer.
        let x = wide.read(second.mixer_logits.row(0), &second.mixer_norm.values);
        let (shortcut_norm, shortcut_logits) = w.shortcut.values.split_at(D);
        let routed_x = wide.read(shortcut_logits, shortcut_norm);
        let queries = self.append(0, &x, at);
        let mixer = self.attention(0, &queries, 0..ids.len(), at);
        let points = [self.points.mixer[1], self.points.latent, self.points.update];
        let behind = |mixer: Vec<f32>| {
            wide.write(&second.mixer_logits, &round(mixer));
            let x = wide.read(second.ffn_logits.row(0), &second.ffn_norm.values);
            (x, None)
        };
        let update = self.mixer_and_moe(points, &w.moe, mixer, &routed_x, behind)?;
        wide.write(&second.ffn_logits, &update);
        let (norm, logits) = w.final_norm.values.split_at(D);
        let mut hidden = wide.read(logits, norm);
        self.show(Shown::Hidden, &mut hidden);
        Ok(hidden)
    }

    /// Gives the drafter the rows of a pass: the token `next` after each and its last hidden state,
    /// fused by `eagle`, as KV rows from position `at` on. `step` is the draft step whose exchange carries them.
    fn feed_drafter(&mut self, step: usize, next: &[u32], hidden: &[f32], at: usize) -> Result<(Vec<f32>, Queries), TpError> {
        let w = self.weights.clone();
        let d = &w.drafter;
        let pair = |(&token, hidden): (&u32, &[f32])| {
            [normed(w.embed.row(token as usize), d.norms.row(Drafter::NORM_E)), normed(hidden, d.norms.row(Drafter::NORM_H))].concat()
        };
        let pairs: Vec<f32> = next.iter().zip(hidden.chunks(D)).flat_map(pair).collect();
        self.agree(bits(&pairs));
        let fused = self.cut(|share| columns(&d.eagle, &pairs, share));
        let fused = round(self.sum(self.points.draft[step][0], fused)?);
        let x = normed(&fused, d.norms.row(Drafter::NORM_ATTENTION));
        let queries = self.append(1, &x, at);
        Ok((fused, queries))
    }

    /// `count` drafts behind row `row` of a pass that started at position `at`. The first one attends with all
    /// of `rows`, as the engine does, which only then learns which row counts.
    fn drafts(&mut self, count: usize, fused: &[f32], queries: &Queries, rows: Range<usize>, at: usize, row: usize) -> Result<Vec<u32>, TpError> {
        let (mut token, mut hidden) = self.draft(0, fused, queries, rows, at, row)?;
        let mut drafts = vec![token];
        for step in 1..count {
            // The draft before it, with the hidden state it came from, at the place it would take.
            let at = self.state.position + step - 1;
            let (fused, queries) = self.feed_drafter(step, &[token], &hidden, at)?;
            (token, hidden) = self.draft(step, &fused, &queries, 0..1, at, 0)?;
            drafts.push(token);
        }
        Ok(drafts)
    }

    /// Draft step `step` from row `row`: the token and the hidden state behind it.
    fn draft(&mut self, step: usize, fused: &[f32], queries: &Queries, rows: Range<usize>, at: usize, row: usize) -> Result<(u32, Vec<f32>), TpError> {
        let w = self.weights.clone();
        let d = &w.drafter;
        let [_, mixer_at, latent_at, update_at, candidates_at] = self.points.draft[step];
        let first = rows.start;
        let mixer = self.attention(1, queries, rows, at);
        let fused = &fused[row * D..][..D];
        let routed_x = normed(fused, d.norms.row(Drafter::NORM_SHORTCUT));
        let behind = |mixer: Vec<f32>| {
            let residual = round(add(&mixer[(row - first) * D..][..D], fused));
            (normed(&residual, d.norms.row(Drafter::NORM_FFN)), Some(residual))
        };
        let update = self.mixer_and_moe([mixer_at, latent_at, update_at], &d.moe, mixer, &routed_x, behind)?;
        let hidden = normed(&update, d.norms.row(Drafter::NORM_OUT));
        let mut logits = self.logits(&d.head, &hidden);
        self.show(Shown::DraftLogits, &mut logits);
        let best = self.best(candidates_at, &logits, SHORTLIST)?[0];
        let token = d.shortlist.values[best as usize] as u32;
        let token = match &mut self.rewrite {
            Some(rewrite) => rewrite(self.state.position + 1 + step, token),
            None => token,
        };
        Ok((token, hidden))
    }

    /// The sum of a mixer and the latent MoE behind it, whose routed experts read `routed_x` and do
    /// not depend on the mixer. `behind` takes the mixer's sum and gives the shared expert's input and
    /// what is to be added to the block's update. Returns the update, in BF16.
    fn mixer_and_moe(
        &mut self,
        [mixer_at, latent_at, update_at]: [usize; 3],
        moe: &Moe,
        mixer: Vec<f32>,
        routed_x: &[f32],
        behind: impl FnOnce(Vec<f32>) -> (Vec<f32>, Option<Vec<f32>>),
    ) -> Result<Vec<f32>, TpError> {
        let (hidden, residual, latent) = match self.schedule {
            Schedule::Blocking => {
                let (x, residual) = behind(self.sum(mixer_at, mixer)?);
                let routed = self.routed(moe, routed_x);
                let latent = self.sum(latent_at, routed)?;
                (self.hidden(&moe.shared.w1, &x), residual, latent)
            }
            Schedule::Overlapped => {
                self.post(mixer_at, mixer)?;
                let routed = self.routed(moe, routed_x);
                self.post(latent_at, routed)?;
                let (x, residual) = behind(self.wait(mixer_at)?);
                let hidden = self.hidden(&moe.shared.w1, &x);
                (hidden, residual, self.wait(latent_at)?)
            }
        };
        let latent: Vec<f32> = latent.chunks(LATENT).flat_map(|sum| rms_norm(sum, &moe.latent_norm.values)).map(bf16).collect();
        self.agree(bits(&latent));
        let residual = residual.unwrap_or_else(|| vec![0.0; latent.len() / LATENT * D]);
        let up = |share| columns(&moe.latent_up, &latent, share);
        let shared = |share| columns(&moe.shared.w2, &hidden, share);
        Ok(round(if self.exchanges == Exchanges::AsRun || matches!(self.mode, Mode::One(Sums::AsBuilt)) {
            // Two sums side by side. The engine stores `latent_up` — with the residual, in the drafter —
            // as BF16, and the shared expert adds its own sum to that.
            let sums = self.cut(|share| [up(share), shared(share)].concat());
            let sums = self.sum(update_at, sums)?;
            let (up, shared) = sums.split_at(sums.len() / 2);
            add(shared, &round(add(up, &residual)))
        } else {
            let sum = self.cut(|share| add(&up(share), &shared(share)));
            add(&self.sum(update_at, sum)?, &residual)
        }))
    }

    fn show(&mut self, what: Shown, values: &mut [f32]) {
        if let Some(observer) = &mut self.observer {
            observer(what, values);
        }
    }

    /// Both ranks have `words`, each for itself, and compute what they send next from them.
    fn agree(&mut self, words: impl IntoIterator<Item = u32>) {
        if let Mode::Rank(paired) = &mut self.mode {
            paired.exchange.agree(words);
        }
    }

    /// The units of a row split that this rank computes: heads, hidden units, tokens.
    fn mine(&self, n: usize) -> Range<usize> {
        match &self.mode {
            Mode::One(_) => 0..n,
            Mode::Rank(paired) => half(paired.rank, n),
        }
    }

    /// What this rank gives to a sum that the plan cuts: `part` over its share of the columns. A
    /// single rank gives the whole sum, in its order.
    fn cut(&self, part: impl Fn(Share) -> Vec<f32>) -> Vec<f32> {
        match &self.mode {
            Mode::One(Sums::AsBuilt) => part(Share::All),
            Mode::One(Sums::RankRoot) => add(&part(Share::Half(0)), &part(Share::Half(1))),
            Mode::Rank(paired) => part(Share::Half(paired.rank)),
        }
    }

    /// Sends this rank's part of the sum of `point` on its way.
    fn post(&mut self, point: usize, part: Vec<f32>) -> Result<(), TpError> {
        if let Mode::Rank(paired) = &mut self.mode {
            paired.exchange.post(point, Op::AllReduce, &part)?;
        }
        assert!(self.held[point].replace(part).is_none(), "point {point} is posted twice");
        Ok(())
    }

    /// The sum of a posted point.
    fn wait(&mut self, point: usize) -> Result<Vec<f32>, TpError> {
        let mut sum = self.held[point].take().expect("a sum is waited for before it is posted");
        if let Mode::Rank(paired) = &mut self.mode {
            paired.exchange.wait(point, &mut sum, paired.timeout)?;
        }
        self.show(Shown::Point(point), &mut sum);
        Ok(sum)
    }

    fn sum(&mut self, point: usize, part: Vec<f32>) -> Result<Vec<f32>, TpError> {
        self.post(point, part)?;
        self.wait(point)
    }

    /// The index of the highest of each row's `n` logits, ties to the lower. A rank knows its half of
    /// them: the two exchange their [`CANDIDATES`] best.
    fn best(&mut self, point: usize, logits: &[f32], n: usize) -> Result<Vec<u32>, TpError> {
        let mine = self.mine(n);
        let own = logits.chunks(n).map(|row| top_candidates(&row[mine.clone()], mine.start as u32, BEST));
        let own: Vec<f32> = own.flat_map(|c| pack_candidates(&c)).collect();
        let row = 2 * BEST;
        let mut merged = match &mut self.mode {
            Mode::One(_) => own,
            Mode::Rank(paired) => {
                let mut both = vec![0.0; 2 * own.len()];
                paired.exchange.all_gather(point, &own, &mut both, paired.timeout)?;
                let (first, second) = both.split_at(own.len());
                let merge = |(a, b)| pack_candidates(&merge_candidates(&unpack_candidates(a), &unpack_candidates(b), BEST));
                first.chunks(row).zip(second.chunks(row)).flat_map(merge).collect()
            }
        };
        self.show(Shown::Point(point), &mut merged);
        Ok(merged.chunks(row).map(|row| unpack_candidates(row)[0].token).collect())
    }

    /// The logits of this rank's rows of `head` for every row of `x`.
    fn logits(&mut self, head: &Grouped, x: &[f32]) -> Vec<f32> {
        self.agree(bits(x));
        let mine = self.mine(head.rows);
        x.chunks(D).flat_map(|x| fill(head.rows, &mine, |row| head.dot(row, x, 0..D))).collect()
    }

    /// The hidden units of a dense network that this rank computes.
    fn hidden(&mut self, w1: &Grouped, x: &[f32]) -> Vec<f32> {
        self.agree(bits(x));
        let mine = self.mine(w1.rows);
        x.chunks(w1.cols).flat_map(|x| fill(w1.rows, &mine, |unit| relu2_bf16(bf16(w1.dot(unit, x, 0..w1.cols)), CLAMP))).collect()
    }

    /// The GDP mixer up to its output projection (K03, K09): row after row, the heads of this rank.
    fn gdp(&mut self, x: &[f32]) -> Vec<f32> {
        self.agree(bits(x));
        let heads = self.mine(GDP_HEADS);
        let mut state = self.state.gdp.clone();
        self.ring.clear();
        let mut out = Vec::with_capacity(x.len() / D * GDP_OUT);
        for x in x.chunks(D) {
            let heads: Vec<_> =
                (0..GDP_HEADS).map(|h| if heads.contains(&h) { gdp_head(&self.weights.gdp, &mut state, h, x) } else { [f32::NAN; DV] }).collect();
            out.extend(heads.concat());
            self.ring.push(state.clone());
        }
        out
    }

    fn dsa(&self, layer: usize) -> &Dsa {
        if layer == 0 {
            &self.weights.dsa
        } else {
            &self.weights.drafter.dsa
        }
    }

    /// Writes the KV rows and indexer keys of the rows `x` from position `at` on (K03, K11). Keys and
    /// values are on both ranks; a rank computes the queries of its heads.
    fn append(&mut self, layer: usize, x: &[f32], at: usize) -> Queries {
        let heads = self.mine(HEADS);
        let mine = heads.start * HEAD_DIM..heads.end * HEAD_DIM;
        let mut queries = Queries { q: Vec::new(), index_q: Vec::new(), head_weights: Vec::new() };
        let mut rows = Vec::new();
        for x in x.chunks(D) {
            let w = self.dsa(layer);
            let project = |rows: Range<usize>| -> Vec<f32> { round(w.qkv_proj.rows_of(rows, x)) };
            queries.q.extend(fill(HEADS * HEAD_DIM, &mine, |row| bf16(w.qkv_proj.dot(row, x, 0..D))));
            let (key, value) = (project(HEADS * HEAD_DIM..(HEADS + 1) * HEAD_DIM), project((HEADS + 1) * HEAD_DIM..(HEADS + 2) * HEAD_DIM));
            let projected: Vec<f32> = (0..IDX_DIM + IDX_HEADS).map(|row| dot_lanes(w.wk_wp.row(row), x)).collect();
            let index = fp8_row(&layer_norm(&projected[..IDX_DIM], &w.k_norm));
            rows.push(KvRow { key: fp8_row(&key), value: fp8_row(&value), index });
            let scale = 1.0 / ((IDX_DIM as f32).sqrt() * (IDX_HEADS as f32).sqrt());
            queries.head_weights.extend(projected[IDX_DIM..].iter().map(|v| v * scale));
            queries.index_q.extend(round(w.wq_b.rows_of(0..IDX_HEADS * IDX_DIM, &round(layer_norm(x, &w.q_norm)))));
        }
        self.agree(bits(x).chain(rows.iter().flat_map(|row| [&row.key, &row.value, &row.index]).flat_map(|values| bits(values))));
        let kv = &mut self.state.kv[layer];
        assert!(at <= kv.len(), "a gap in the KV rows");
        kv.truncate(at);
        kv.extend(rows);
        queries
    }

    /// Attention of the rows `rows` of a pass that started at position `at`, with its output projection.
    fn attention(&mut self, layer: usize, queries: &Queries, rows: Range<usize>, at: usize) -> Vec<f32> {
        let kv = &self.state.kv[layer];
        let picked: Vec<Vec<usize>> = rows.clone().map(|row| pick(&kv[..at + row + 1], queries, row)).collect();
        self.agree(picked.iter().flatten().map(|&position| position as u32));
        let out: Vec<f32> = rows.zip(&picked).flat_map(|(row, picked)| self.attend(layer, picked, queries, row)).collect();
        self.cut(|share| columns(&self.dsa(layer).o_proj, &out, share))
    }

    /// The heads of this rank for one row, over the positions `picked` (K12).
    fn attend(&self, layer: usize, picked: &[usize], queries: &Queries, row: usize) -> Vec<f32> {
        let kv = &self.state.kv[layer];
        let mut out = vec![f32::NAN; HEADS * HEAD_DIM];
        for h in self.mine(HEADS) {
            let q = &queries.q[(row * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
            let scores: Vec<f32> = picked.iter().map(|&p| dot(&kv[p].key, q) * (1.0 / (HEAD_DIM as f32).sqrt())).collect();
            let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let shares: Vec<f32> = scores.iter().map(|v| (v - highest).exp()).collect();
            let total: f32 = shares.iter().sum();
            let head = &mut out[h * HEAD_DIM..][..HEAD_DIM];
            head.fill(0.0);
            for (share, &p) in shares.iter().zip(picked) {
                head.iter_mut().zip(&kv[p].value).for_each(|(o, v)| *o += share / total * v);
            }
        }
        round(out)
    }

    /// The routed experts of the rows `x`, up to the sum over the experts of a row (K05, K03, K06 or K08).
    fn routed(&mut self, moe: &Moe, x: &[f32]) -> Vec<f32> {
        let routes: Vec<Vec<(usize, f32)>> = x.chunks(D).map(|x| route(moe, x)).collect();
        let input = |x: &[f32]| {
            let mut input = moe.latent_down.rows_of(0..LATENT, x);
            if moe.rotated {
                wht64(&mut input, SIGN_MASK);
            }
            input.iter().map(|&v| fp16(v)).collect::<Vec<f32>>()
        };
        let inputs: Vec<f32> = x.chunks(D).flat_map(input).collect();
        self.agree(bits(&inputs).chain(routes.iter().flatten().flat_map(|&(expert, weight)| [expert as u32, weight.to_bits()])));
        let mine = self.mine(HIDDEN);
        let row = |(input, route): (&[f32], &Vec<(usize, f32)>)| {
            let experts = route.iter().map(|&(expert, weight)| {
                let expert = &moe.experts[expert];
                let mut hidden = fill(HIDDEN, &mine, |unit| relu2_f32(dot(expert.w1.row(unit), input), CLAMP) * 0.25);
                if moe.rotated {
                    // Whole blocks of 64 hidden units: a rank rotates its own.
                    wht64(&mut hidden[mine.clone()], SIGN_MASK);
                }
                hidden.iter_mut().for_each(|v| *v = fp16(*v));
                (expert, hidden, weight)
            });
            let experts: Vec<(&Expert, Vec<f32>, f32)> = experts.collect();
            self.cut(|share| {
                let units = share.of(HIDDEN);
                let of = |latent: usize, (expert, hidden, weight): &(&Expert, Vec<f32>, f32)| {
                    dot(&expert.w2.row(latent)[units.clone()], &hidden[units.clone()]) * weight * 4.0
                };
                (0..LATENT).map(|latent| experts.iter().map(|e| of(latent, e)).sum()).collect()
            })
        };
        inputs.chunks(LATENT).zip(&routes).flat_map(row).collect()
    }
}

/// The three residual streams of every row, in BF16 (K01, K02).
struct Wide(Vec<f32>);

impl Wide {
    /// The embedding of each token, in all three streams.
    fn new(embed: &Matrix, ids: &[u32]) -> Wide {
        Wide(ids.iter().flat_map(|&id| [embed.row(id as usize); 3].concat()).collect())
    }

    /// The streams mixed by `logits`, normed with `weight`.
    fn read(&self, logits: &[f32], weight: &[f32]) -> Vec<f32> {
        let g: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let row = |s: &[f32]| -> Vec<f32> { (0..D).map(|i| g[0] * s[i] + g[1] * s[D + i] + g[2] * s[2 * D + i]).collect() };
        self.0.chunks(3 * D).flat_map(|streams| normed(&row(streams), weight)).collect()
    }

    /// Lets a sublayer's update into the streams, by the write and retention logits of `logits`.
    fn write(&mut self, logits: &Matrix, update: &[f32]) {
        for (streams, update) in self.0.chunks_mut(3 * D).zip(update.chunks(D)) {
            for (s, stream) in streams.chunks_mut(D).enumerate() {
                let (write, retain) = (2.0 * sigmoid(logits.row(1)[s]), 1.0 - 0.1 * sigmoid(-logits.row(2)[s]));
                stream.iter_mut().zip(update).for_each(|(v, u)| *v = bf16(*v * retain + write * u));
            }
        }
    }
}

/// One token through head `h` of the GDP mixer (K09): convolution, decay, reflections, read, gate, norm.
fn gdp_head(w: &Gdp, state: &mut GdpState, h: usize, x: &[f32]) -> [f32; DV] {
    let input = |channel: usize| bf16(w.wqkv_gate.dot(channel, x, 0..D));
    let conv = &mut state.conv;
    let mut mixed = |channels: Range<usize>| -> Vec<f32> {
        let one = |channel: usize| {
            let (seen, c, u) = (&mut conv[channel * (CONV - 1)..][..CONV - 1], w.conv1d.row(channel), input(channel));
            let sum = seen[0] * c[0] + seen[1] * c[1] + seen[2] * c[2] + u * c[3];
            seen.rotate_left(1);
            seen[2] = u;
            silu(sum)
        };
        channels.map(one).collect()
    };
    // The parts lie one after the other, each head by head.
    let unit = |vector: &[f32]| -> Vec<f32> {
        let scale = 1.0 / (vector.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        vector.iter().map(|v| v * scale).collect()
    };
    let part = |first: usize, unit: usize, len: usize| first + unit * len..first + (unit + 1) * len;
    let query = mixed(part(0, h, DK));
    let project = |row: usize| dot(w.decay_beta.row(row), x);
    let s = &mut state.s[h * DV * DK..][..DV * DK];
    let decay = (-w.decay.row(0)[h].exp() * softplus(project(h) + w.decay.row(1)[h])).exp();
    s.iter_mut().for_each(|v| *v *= decay);
    for j in h * NH..(h + 1) * NH {
        let step = sigmoid(project(GDP_HEADS + j));
        let key = unit(&mixed(part(GDP_Q, j, DK)));
        let value = mixed(part(GDP_Q + GDP_K, j, DV));
        for (row, value) in s.chunks_mut(DK).zip(&value) {
            let change = (value - dot(row, &key)) * step;
            row.iter_mut().zip(&key).for_each(|(s, k)| *s += change * k);
        }
    }
    let query: Vec<f32> = unit(&query).into_iter().map(|v| v * (1.0 / (DK as f32).sqrt())).collect();
    let mut y = [0f32; DV];
    for (a, (y, row)) in y.iter_mut().zip(s.chunks(DK)).enumerate() {
        *y = dot(row, &query) * silu(input(CHANNELS + h * DV + a));
    }
    let scale = 1.0 / (y.iter().map(|v| v * v).sum::<f32>() / DV as f32 + 1e-5).sqrt();
    y.iter_mut().zip(&w.o_norm.values[h * DV..]).for_each(|(y, norm)| *y = bf16(*y * scale * norm));
    y
}

/// The visible positions that row `row` of `queries` attends to (K11): all of them, or the indexer's best.
fn pick(visible: &[KvRow], queries: &Queries, row: usize) -> Vec<usize> {
    let index_q = &queries.index_q[row * IDX_HEADS * IDX_DIM..][..IDX_HEADS * IDX_DIM];
    let head_weights = &queries.head_weights[row * IDX_HEADS..][..IDX_HEADS];
    let mut picked: Vec<usize> = (0..visible.len()).collect();
    if visible.len() > TOP_K {
        let score = |kv: &KvRow| -> f32 { index_q.chunks(IDX_DIM).zip(head_weights).map(|(q, w)| w * dot(q, &kv.index).max(0.0)).sum() };
        let scores: Vec<f32> = visible.iter().map(score).collect();
        // The highest scores, ties to the later position; then in order of position.
        picked.sort_by(|&a, &b| compare(scores[b], scores[a]).then(b.cmp(&a)));
        picked.truncate(TOP_K);
        picked.sort_unstable();
    }
    picked
}

/// The experts of one token and their weights (K05): the highest `sigmoid(logit) + bias`, ties to the lower id.
fn route(moe: &Moe, x: &[f32]) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = (0..EXPERTS).map(|e| sigmoid(dot(moe.gate.row(e), x))).collect();
    let key = |e: usize| scores[e] + moe.router_biases.values[e];
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| compare(key(b), key(a)).then(a.cmp(&b)));
    order.truncate(ROUTED);
    let total: f32 = order.iter().map(|&e| scores[e]).sum();
    order.into_iter().map(|e| (e, scores[e] / total * ROUTED_SCALE)).collect()
}

/// `n` values of which only those of `mine` are computed; NaN for the rest.
fn fill(n: usize, mine: &Range<usize>, value: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..n).map(|i| if mine.contains(&i) { value(i) } else { f32::NAN }).collect()
}

/// The sums of `W·x` over the columns of `share`, for every row of `x`.
fn columns(w: &Grouped, x: &[f32], share: Share) -> Vec<f32> {
    x.chunks(w.cols).flat_map(|x| (0..w.rows).map(move |row| w.dot(row, x, share.of(w.cols)))).collect()
}

/// RMSNorm of every row of `x`, in BF16.
fn normed(x: &[f32], weight: &[f32]) -> Vec<f32> {
    x.chunks(weight.len()).flat_map(|x| rms_norm(x, weight)).map(bf16).collect()
}

/// LayerNorm; `norm` holds the weight and, below it, the bias.
fn layer_norm(x: &[f32], norm: &Matrix) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (variance + 1e-6).sqrt();
    x.iter().zip(norm.row(0).iter().zip(norm.row(1))).map(|(v, (weight, bias))| (v - mean) * scale * weight + bias).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The dot product in the order that K11 defines for the indexer's projection: 64 strided sums, then
/// neighbours, then pairs at distance 16, 8, 4, 2, 1.
fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    let mut strided = [0f32; 64];
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        strided[i % 64] += a * b;
    }
    let mut lanes: Vec<f32> = strided.chunks(2).map(|pair| pair[0] + pair[1]).collect();
    while lanes.len() > 1 {
        let (low, high) = lanes.split_at(lanes.len() / 2);
        lanes = add(low, high);
    }
    lanes[0]
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// Every value in BF16.
fn round(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(bf16).collect()
}

/// The order of two values that a rank must know: a NaN here is a weight it may not read.
fn compare(a: f32, b: f32) -> std::cmp::Ordering {
    a.partial_cmp(&b).expect("a rank compares a value that only its peer has")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The LayerNorm behind K11's `x_ln` is written three times: in the reference of sparkplug-core, in the drafter of
    /// sparkplug-eagle3 and in the ranks of sparkplug-tp. Each has this test, with the same rows and digests: who changes
    /// the order of a sum in one of them changes it in all three. In FP32, as BF16 hides most of it. One value in 64 is
    /// 1,024 times larger, and the seed is one whose rows show a mean or a variance added in 8 to 256 lanes, in
    /// pairs, backwards or as the kernel adds it.
    #[test]
    fn layer_norm_has_the_bits_of_its_two_copies() {
        for (d, want) in [(300, 0x2F00_071E_39EF_76A0u64), (3072, 0x54D8_C001_1C29_18F2)] {
            let mut state = 811u32;
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state
            };
            let half_to_one = |r: u32| f32::from_bits(0x3F00_0000 | r & 0x007F_0000);
            let (mut x, mut weight, mut bias) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..d {
                let r = next();
                let exponent = 120 + (r >> 8 & 7) + if r >> 11 & 63 == 0 { 10 } else { 0 };
                x.push(f32::from_bits(r & 0x807F_0000 | exponent << 23));
                weight.push(half_to_one(next()));
                bias.push((half_to_one(next()) - 0.75) / 16.0);
            }
            let y = layer_norm(&x, &Matrix { rows: 2, cols: d, values: [weight, bias].concat() });
            assert_eq!(y.len(), d);
            let digest = y.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01B3));
            assert_eq!(digest, want, "{d} values: {digest:#018x}");
        }
    }
}

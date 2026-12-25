//! An engine of several slots in a test's hands, for the program of any model. The test says which
//! requests run side by side, and afterwards sees what every token of a request was chosen from and what
//! the request's slot held when it ended.
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sparkplug_core::arch::{GridBitmap, ModelArch, StateGeometry};
use sparkplug_core::backend::{Backend, Dev, KernelCall, SpkSlotView, SpkStepCtl};
use sparkplug_core::engine::{
    emitted_tokens, Engine, EngineConfig, EngineParts, Event, GenerateRequest, Generation, HeadConfig, HostDraftConfig, HostDrafterFactory, Timings,
    TokenLogprobs,
};
use sparkplug_core::error::StateError;
use sparkplug_core::ids::{Position, SlotId, TokenId};
use sparkplug_core::numerics::f32_slice;
use sparkplug_core::sampler::sample_logits;
use sparkplug_core::state::{CheckpointKind, Outcome, PoolStats, SlotLease};
use sparkplug_core::testing::{InterposedBackend, SampleRewrite, SharedBackend, SharedPool};
use sparkplug_core::weights::WeightStore;
use sparkplug_core::{CachePolicy, HostStatePool, PoolConfig, StatePool};

use super::dense::{logprobs, same_bits};

/// How long a test waits for the engine. One that waits longer fails and does not hang: an engine whose
/// thread has panicked never says so to a request that is still in its queue.
const PATIENCE: Duration = Duration::from_secs(300);

pub struct Options {
    pub slots: u32,
    /// Requests that run at a time: all the slots, or fewer.
    pub concurrency: u32,
    pub max_prefill_rows: u32,
    /// Tokens a slot holds.
    pub capacity: u32,
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
    pub anchor_interval: u32,
    pub fork_threshold: f32,
    pub host: Option<HostDrafterFactory>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            slots: 4,
            concurrency: 4,
            max_prefill_rows: 512,
            capacity: 512,
            checkpoint_budget: 64 << 20,
            turn_keep: 8,
            anchor_interval: 4096,
            fork_threshold: 0.5,
            host: None,
        }
    }
}

/// A point at which a test can hold the engine. Requests are numbered as they get their slots. That is as they
/// were submitted, unless one waits for what another reads of its prompt and a third comes after both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Moment {
    /// The request is about to get its slot.
    Admits(usize),
    /// So many positions of the request's text are final.
    Commits(usize, Position),
}

/// What a request's steps computed, and what its slot held when it ended.
#[derive(Clone, Default)]
pub struct Seen {
    pub slot: SlotId,
    /// The position its prefill began at.
    pub restored: Position,
    /// The scores that K14 chose each token from. None of a request whose tokens the host chooses, as it
    /// does when logprobs are wanted.
    pub logits: Vec<Vec<f32>>,
    /// The tokens the slot had read.
    pub history: Vec<TokenId>,
    /// The KV rows of the history, and its index keys.
    pub kv: Vec<u8>,
    pub keys: Vec<u8>,
    /// The recurrent state after it: the ring entry of the last step that K14 ended.
    pub state: Vec<u8>,
    /// The states that are kept of it, by position.
    pub checkpoints: Vec<(Position, Vec<u8>)>,
    view: SpkSlotView,
    ring_base: Option<u32>,
}

impl Seen {
    /// The last position within `n` tokens that a state is kept of; the beginning, if of none.
    pub fn kept_within(&self, n: usize) -> Position {
        self.checkpoints.iter().map(|c| c.0).filter(|&p| p <= n as Position).max().unwrap_or(0)
    }

    /// The last position that a state is kept of.
    pub fn kept(&self) -> Position {
        self.kept_within(self.history.len())
    }
}

struct Hold {
    when: Box<dyn Fn(Moment) -> bool + Send>,
    reached: Sender<()>,
    go: Receiver<()>,
}

#[derive(Default)]
struct Book {
    requests: Vec<Seen>,
    /// The positions that became final, in the order they did, and whose.
    commits: Vec<(usize, Position)>,
    /// The request that a slot has served last.
    of_slot: HashMap<SlotId, usize>,
    /// The tokens that a request is made to say.
    says: HashMap<usize, Vec<TokenId>>,
    /// The score that was raised for the token K14 is to choose, and what it was.
    raised: Option<(Dev, [u8; 4])>,
    holds: Vec<Hold>,
}

/// The engine, held. It goes on when this is dropped.
pub struct Held {
    reached: Receiver<()>,
    _go: Sender<()>,
}

impl Held {
    /// Returns when the engine stands at the moment asked for. A request that fails before never gets there.
    pub fn wait(&self) {
        self.reached.recv_timeout(PATIENCE).expect("the engine never came to the moment it was to be held at");
    }
}

pub struct Running {
    number: usize,
    pub generation: Generation,
}

/// A request that has ended.
pub struct Done {
    pub events: Vec<Event>,
    pub tokens: Vec<TokenId>,
    pub seen: Seen,
}

impl Done {
    fn timings(&self) -> &Timings {
        match self.events.last() {
            Some(Event::Finished { timings, .. }) => timings,
            e => panic!("the request ended with {e:?}"),
        }
    }

    /// The most requests that decoded in one step of this one.
    pub fn batch(&self) -> u32 {
        self.timings().max_batch
    }

    /// The steps it decoded in, after its first token.
    pub fn steps(&self) -> u32 {
        self.timings().steps
    }

    /// What the slot had to read for this answer to `request`: the last token is nobody's input.
    pub fn read(&self, request: &GenerateRequest) -> Vec<TokenId> {
        [request.prompt.as_slice(), &self.tokens[..self.tokens.len().saturating_sub(1)]].concat()
    }

    /// Holds the answer to a reference's `scores` after each token of [`Done::read`]: it is as long as
    /// `request` and a slot of `capacity` tokens allow, and the program chose every token of it from
    /// those scores, bit for bit, and as the request asks. So the slot has read what it had to.
    pub fn check_answer(&self, what: &str, request: &GenerateRequest, capacity: usize, scores: &[Vec<f32>]) {
        let (tokens, first, s) = (&self.tokens, request.prompt.len(), &request.sampling);
        let stop = tokens.iter().position(|t| request.stop_token_ids.contains(t)).map(|i| i + 1);
        let most = (request.max_new_tokens as usize).min(capacity + 1 - first);
        assert_eq!(tokens.len(), stop.unwrap_or(most), "{what}: {:?}", self.events.last());
        let logprobs = logprobs(&self.events);
        for (i, want) in scores[first - 1..].iter().enumerate() {
            let position = (first + i) as u64;
            assert_eq!(tokens[i], sample_logits(want, s.temperature, s.top_k, s.top_p, s.min_p, s.seed, position).token, "{what}: token {i}");
            match request.logprobs {
                None => assert!(same_bits(&self.seen.logits[i], want), "{what}: the scores of token {i} are up to {} off", apart(&self.seen.logits[i], want)),
                Some(n) => assert_eq!(logprobs[i], scored(want, tokens[i], n as usize), "{what}: the logprobs of token {i}"),
            }
        }
        assert!(self.seen.history == self.read(request), "{what}: what the slot has read");
    }
}

/// The largest difference between two lists of scores.
pub fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// The logprobs of a token and of the `n` best, as the engine's host sampler takes them from scores.
fn scored(z: &[f32], token: TokenId, n: usize) -> TokenLogprobs {
    let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = z.iter().map(|z| ((z - top) as f64).exp()).sum::<f64>().ln() as f32 + top;
    let mut order: Vec<usize> = (0..z.len()).collect();
    order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
    TokenLogprobs { token, logprob: z[token as usize] - sum, top: order[..n].iter().map(|&i| (i as TokenId, z[i] - sum)).collect() }
}

pub struct Slots {
    pub engine: Engine,
    pub pool: SharedPool<HostStatePool>,
    pub backend: SharedBackend,
    book: Arc<Mutex<Book>>,
    submitted: Cell<usize>,
}

impl Slots {
    pub fn open(weights: Arc<dyn WeightStore>, arch: Arc<dyn ModelArch>, o: Options) -> Slots {
        let (book, mut backend) = (Arc::new(Mutex::new(Book::default())), SharedBackend::new());
        let cfg = PoolConfig { slots: o.slots, capacity_tokens: o.capacity as u64, checkpoint_budget: o.checkpoint_budget, turn_keep: o.turn_keep };
        let pool = HostStatePool::new(arch.state_geometry(), cfg, &mut backend).unwrap().with_policy(o.anchor_interval, o.fork_threshold);
        let pool = SharedPool::new(pool);
        let watched = Watched { pool: pool.clone(), backend: backend.clone(), book: book.clone() };
        let mut cfg = EngineConfig {
            max_context: o.capacity,
            max_prefill_rows: o.max_prefill_rows,
            max_concurrency: o.concurrency,
            queue_capacity: 64,
            default_k: 0,
            head: HeadConfig { screen: false, ..Default::default() },
            ..Default::default()
        };
        if o.host.is_some() {
            cfg.host_drafts = HostDraftConfig { max_k: arch.spec().max_window_k };
        }
        let interposed = InterposedBackend::new(backend.clone()).rewrite_sample(script(book.clone(), backend.clone())).after(scores(book.clone()));
        let parts = EngineParts { arch, weights, backend: Box::new(interposed), pool: Box::new(watched) };
        Slots { engine: Engine::open_with_drafter(cfg, parts, o.host).unwrap(), pool, backend, book, submitted: Cell::new(0) }
    }

    /// Holds the engine the first time `when` is so.
    pub fn hold(&self, when: impl Fn(Moment) -> bool + Send + 'static) -> Held {
        let ((reached, wait), (go, going)) = (channel(), channel());
        self.book.lock().unwrap().holds.push(Hold { when: Box::new(when), reached, go: going });
        Held { reached: wait, _go: go }
    }

    pub fn submit(&self, r: GenerateRequest) -> Running {
        let number = self.submitted.replace(self.submitted.get() + 1);
        Running { number, generation: self.engine.submit(r).unwrap() }
    }

    /// The number the next request will have.
    pub fn next(&self) -> usize {
        self.submitted.get()
    }

    pub fn finish(&self, r: Running) -> Done {
        let (ended, end) = channel();
        std::thread::spawn(move || ended.send(r.generation.collect_blocking()));
        let events = end.recv_timeout(PATIENCE).expect("the engine never ended the request");
        Done { tokens: emitted_tokens(&events), events, seen: self.book.lock().unwrap().requests[r.number].clone() }
    }

    /// What the engine has done so far: which request's text grew, and to how many positions.
    pub fn commits(&self) -> Vec<(usize, Position)> {
        self.book.lock().unwrap().commits.clone()
    }

    /// Submits `requests` while the engine waits, so that it admits as many as run at a time before the
    /// first of them runs.
    pub fn submit_all(&self, requests: Vec<GenerateRequest>) -> Vec<Running> {
        let first = self.next();
        let held = self.hold(move |m| m == Moment::Admits(first));
        let running: Vec<Running> = requests.into_iter().map(|r| self.submit(r)).collect();
        held.wait();
        running
    }

    /// Runs `requests` side by side, as many as run at a time.
    pub fn run_all(&self, requests: Vec<GenerateRequest>) -> Vec<Done> {
        self.submit_all(requests).into_iter().map(|r| self.finish(r)).collect()
    }

    /// Runs requests side by side whose answers are given: the model says these tokens, as far as a request
    /// lets it, whatever it would have said. The scores are its own.
    pub fn run_all_saying(&self, requests: Vec<(GenerateRequest, Vec<TokenId>)>) -> Vec<Done> {
        let (requests, says): (Vec<_>, Vec<_>) = requests.into_iter().unzip();
        self.book.lock().unwrap().says.extend((self.next()..).zip(says));
        self.run_all(requests)
    }

    pub fn run(&self, r: GenerateRequest) -> Done {
        self.finish(self.submit(r))
    }
}

fn step_ctl(backend: &mut dyn Backend, at: Dev) -> SpkStepCtl {
    let mut ctl = [0u8; SpkStepCtl::BYTES];
    backend.read(at, &mut ctl).unwrap();
    SpkStepCtl::from_bytes(&ctl)
}

/// Makes K14 choose the token that a request is to say next, by a score that no other has.
fn script(book: Arc<Mutex<Book>>, mut backend: SharedBackend) -> SampleRewrite {
    Box::new(move |a| {
        let ctl = step_ctl(&mut backend, a.ctl);
        let mut book = book.lock().unwrap();
        let request = book.of_slot[&ctl.slot_id];
        if let Some(says) = book.says.get(&request) {
            let (at, mut own) = (a.logits + says[book.requests[request].logits.len()] as u64 * 4, [0; 4]);
            backend.read(at, &mut own).unwrap();
            backend.write(at, &f32::MAX.to_le_bytes()).unwrap();
            book.raised = Some((at, own));
        }
        a
    })
}

/// Files the rows of logits whose tokens K14 emitted under the request it emitted them for.
fn scores(book: Arc<Mutex<Book>>) -> sparkplug_core::testing::AfterLaunch {
    Box::new(move |call, backend| {
        let KernelCall::SampleVerify(a) = call else { return };
        let ctl = step_ctl(backend, a.ctl);
        let mut book = book.lock().unwrap();
        if let Some((at, own)) = book.raised.take() {
            backend.write(at, &own).unwrap();
        }
        let mut rows = vec![0u8; ctl.n_emit as usize * a.vocab as usize * 4];
        backend.read(a.logits, &mut rows).unwrap();
        let request = book.of_slot[&ctl.slot_id];
        let seen = &mut book.requests[request];
        seen.logits.extend(f32_slice(&rows).chunks(a.vocab as usize).map(<[f32]>::to_vec));
        seen.ring_base = Some(ctl.ring_base);
    })
}

/// The engine's pool, which keeps the book.
struct Watched {
    pool: SharedPool<HostStatePool>,
    backend: SharedBackend,
    book: Arc<Mutex<Book>>,
}

impl Watched {
    fn at(&self, m: Moment) {
        let hold = {
            let holds = &mut self.book.lock().unwrap().holds;
            holds.iter().position(|h| (h.when)(m)).map(|i| holds.remove(i))
        };
        if let Some(h) = hold {
            // The test lets go by dropping its end; it may never have waited.
            let _ = h.reached.send(());
            let _ = h.go.recv();
        }
    }

    fn read(&self, at: Dev, bytes: u64) -> Vec<u8> {
        if bytes == 0 {
            return vec![];
        }
        self.backend.read_bytes(at, bytes as usize)
    }
}

impl StatePool for Watched {
    fn geometry(&self) -> &StateGeometry {
        self.pool.geometry()
    }

    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.acquire_with(prompt, policy, drafts, false, sink)
    }

    fn acquire_with(
        &mut self,
        prompt: &[TokenId],
        policy: CachePolicy,
        drafts: bool,
        fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<SlotLease, StateError> {
        let number = self.book.lock().unwrap().requests.len();
        self.at(Moment::Admits(number));
        let lease = self.pool.acquire_with(prompt, policy, drafts, fork_parent, sink)?;
        let seen = Seen { slot: lease.slot, restored: lease.restored_to, view: self.pool.slot_view(&lease), ..Default::default() };
        let mut book = self.book.lock().unwrap();
        book.requests.push(seen);
        book.of_slot.insert(lease.slot, number);
        Ok(lease)
    }

    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        self.pool.commit(lease, tokens, upto);
        let number = {
            let mut book = self.book.lock().unwrap();
            let number = book.of_slot[&lease.slot];
            book.commits.push((number, upto));
            number
        };
        self.at(Moment::Commits(number, upto));
    }

    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        let (slot, history) = (lease.slot, self.pool.history(lease.slot));
        self.pool.release(lease, outcome);
        let mut book = self.book.lock().unwrap();
        let number = book.of_slot[&slot];
        let (seen, g, n) = (&mut book.requests[number], self.pool.geometry(), history.len() as u64);
        seen.kv = self.read(seen.view.kv_rows[0], n * g.kv_row_bytes as u64);
        seen.keys = self.read(seen.view.index_keys[0], n * g.index_key_bytes as u64);
        if let Some(e) = seen.ring_base {
            seen.state = self.read(seen.view.ring + e as u64 * g.recurrent_bytes, g.recurrent_bytes);
        }
        seen.checkpoints = self.pool.checkpoints(slot).into_iter().map(|(at, _, dev)| (at, self.read(dev, g.recurrent_bytes))).collect();
        seen.history = history;
    }

    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
        self.pool.prefill_pass_rows(lease, start, max_rows)
    }

    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
        self.pool.wanted_checkpoints(lease, start, len)
    }

    fn store_checkpoint(&mut self, lease: &mut SlotLease, at: Position, kind: CheckpointKind, entry: u8, sink: &mut dyn Backend) -> Result<(), StateError> {
        self.pool.store_checkpoint(lease, at, kind, entry, sink)
    }

    fn checkpoint_staging(&self) -> Dev {
        self.pool.checkpoint_staging()
    }

    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        self.pool.absorb_checkpoints_at(lease, record, positions, sink)
    }

    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        self.pool.slot_view(lease)
    }

    fn stats(&self) -> PoolStats {
        self.pool.stats()
    }

    fn history(&self, slot: SlotId) -> Vec<TokenId> {
        self.pool.history(slot)
    }

    fn drafted(&self, slot: SlotId) -> Position {
        self.pool.drafted(slot)
    }

    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
        self.pool.checkpoints(slot)
    }
}

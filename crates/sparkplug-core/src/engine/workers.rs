//! The threads that draw tokens beside the engine's thread, while the device waits for them.
//!
//! What the host finds for an entry of a step depends on the entry's own rows and request, and on nothing else
//! ([`Logits::draw`]). So several entries can be drawn at the same time, each by whoever is free, and what comes
//! out is what one thread finds that draws them one after the other: the tokens, their log-probabilities, what a
//! sampler remembers of the text, and the counts, which are added up in the order of the entries.
//!
//! The engine's thread draws as well, takes one entry after the other as the workers do, and waits only for those
//! that somebody has begun. A worker that is late finds less to do, or nothing. An entry that is alone is drawn
//! where it is: no thread hears of it, and an engine that never has two has no workers.
//!
//! **Who draws what.** Whoever is free takes the entry that takes longest ([`Entry::weight`]). But a machine can have
//! processors of two kinds, and a worker may run on a slow one. So the engine's thread keeps an entry if a worker that
//! is [`SLOWER`] times as slow would have it done later than the engine's thread alone would have all of them, and it
//! keeps one in any case. Where one request asks for log-probabilities and the others do not, it is that one. Of two
//! that take equally long it keeps both, of three one. Then a step takes hardly longer than without workers, wherever
//! they run.
//!
//! **Who has what.** The entries' requests belong to the engine's thread, which cannot lend a thread that outlives
//! the step a reference to them. So what a request is drawn with ([`Drawing`]) goes to the thread and comes back,
//! and what the thread leaves behind is good for nothing until then ([`Lent`]). It comes back from a draw that
//! panics, too. That panic is the engine's, and goes on where the engine waits.
use std::any::Any;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

use smallvec::SmallVec;

use super::host::{Drawing, Drawn, Entry, Logits};
use super::{locked, Constraint, GenerateRequest, MAX_STEP_BATCH};
use crate::backend::SpkStepCtl;
use crate::ids::TokenId;
use crate::sampled_drafts::Coupled;
use crate::sampler::{GraphSampler, RowSampler, Sampler};

/// How many there are at most, beside the engine's thread. On fast processors three find the log-probabilities of
/// eight slots in 1.5 ms instead of 5.1, and seven save 0.5 ms more `[MEASURED-CPU: GB10]`.
const WORKERS: usize = 3;

/// How many times as long as the engine's thread a worker may take for an entry. Log-probabilities take 2.9 times as
/// long on an A725 core of a GB10 as on an X925 `[MEASURED-CPU]`.
const SLOWER: usize = 3;

pub(super) struct Workers {
    threads: Vec<JoinHandle<()>>,
    /// How many there may be. They come when there is work for them, and stay.
    most: usize,
    board: Arc<Board>,
}

/// What the engine's thread and the workers have in common.
#[derive(Default)]
struct Board {
    jobs: Mutex<Jobs>,
    /// There is a job, or there will be none any more.
    posted: Condvar,
    /// The last job is done.
    finished: Condvar,
}

#[derive(Default)]
struct Jobs {
    /// Those nobody has begun, the one that takes longest first.
    open: VecDeque<Job>,
    done: Vec<Done>,
    /// How many there are, in whatever state.
    all: usize,
    closed: bool,
}

/// An entry on its way to whoever draws it.
struct Job {
    entry: usize,
    first: usize,
    ctl: SpkStepCtl,
    lent: Lent,
    logits: Arc<Logits>,
}

/// An entry on its way back.
struct Done {
    entry: usize,
    lent: Lent,
    /// Or what the draw panicked with.
    drawn: Result<Drawn, Box<dyn Any + Send>>,
}

/// What the tokens of a request are drawn with, while they are. In its place the request has an empty one.
struct Lent {
    req: GenerateRequest,
    sampler: Box<dyn Sampler>,
    constraint: Option<Box<dyn Constraint>>,
    masks: Vec<u64>,
    emitted: Vec<TokenId>,
    coupled: Coupled,
}

impl Workers {
    /// As many as there are other processors to run them, up to [`WORKERS`].
    pub fn new() -> Workers {
        let others = std::thread::available_parallelism().map_or(0, |n| n.get() - 1);
        Workers::up_to(WORKERS.min(others))
    }

    fn up_to(most: usize) -> Workers {
        Workers { threads: vec![], most, board: Arc::default() }
    }

    /// What the host finds for each of `entries` in `logits`, in their order. `rows` is for those that the calling
    /// thread draws.
    pub fn draw(&mut self, logits: &Arc<Logits>, rows: &mut RowSampler, entries: &mut [Entry<'_>]) -> SmallVec<[Drawn; MAX_STEP_BATCH as usize]> {
        // With the one that takes longest first.
        let mut order: SmallVec<[(usize, usize); MAX_STEP_BATCH as usize]> = entries.iter().map(Entry::weight).zip(0..).collect();
        order.sort_unstable_by_key(|&(weight, _)| Reverse(weight));
        let all: usize = order.iter().map(|&(weight, _)| weight).sum();
        let kept = order.partition_point(|&(weight, _)| weight * SLOWER > all).max(1);
        let helpers = self.helpers(entries.len().saturating_sub(kept));
        if helpers == 0 {
            return entries.iter_mut().map(|e| logits.draw(rows, e)).collect();
        }
        let mut jobs = order.iter().map(|&(_, entry)| {
            let (e, mut lent) = (&mut entries[entry], Lent::empty());
            e.drawing.swap(lent.drawing());
            Job { entry, first: e.first, ctl: *e.ctl, lent, logits: logits.clone() }
        });
        let mine: SmallVec<[Job; 2]> = jobs.by_ref().take(kept).collect();
        self.board.post(order.len(), jobs);
        (0..helpers).for_each(|_| self.board.posted.notify_one());
        mine.into_iter().for_each(|job| self.board.finish(job.run(rows)));
        while let Some(job) = self.board.take() {
            self.board.finish(job.run(rows));
        }
        let mut drawn = SmallVec::new();
        let mut panicked = None;
        for (e, mut done) in entries.iter_mut().zip(self.board.collect()) {
            e.drawing.swap(done.lent.drawing());
            match done.drawn {
                Ok(d) => drawn.push(d),
                Err(with) => panicked = panicked.or(Some(with)),
            }
        }
        if let Some(with) = panicked {
            resume_unwind(with);
        }
        drawn
    }

    /// How many workers there are for `jobs` jobs.
    fn helpers(&mut self, jobs: usize) -> usize {
        while self.threads.len() < jobs.min(self.most) {
            let board = self.board.clone();
            match std::thread::Builder::new().name("sparkplug-draw".into()).spawn(move || board.work()) {
                Ok(t) => self.threads.push(t),
                // The system has none left. The engine's thread does what nobody else does.
                Err(_) => self.most = self.threads.len(),
            }
        }
        jobs.min(self.threads.len())
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        locked(&self.board.jobs).closed = true;
        self.board.posted.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Board {
    /// Hands out `open`. There are `all` jobs, with those the engine's thread has kept.
    fn post(&self, all: usize, open: impl Iterator<Item = Job>) {
        let mut jobs = locked(&self.jobs);
        jobs.all = all;
        jobs.open.extend(open);
    }

    fn take(&self) -> Option<Job> {
        locked(&self.jobs).open.pop_front()
    }

    fn finish(&self, done: Done) {
        let mut jobs = locked(&self.jobs);
        jobs.done.push(done);
        let last = jobs.done.len() == jobs.all;
        drop(jobs);
        if last {
            self.finished.notify_one();
        }
    }

    /// All jobs in the order of their entries, once they are done.
    fn collect(&self) -> SmallVec<[Done; MAX_STEP_BATCH as usize]> {
        let mut jobs = self.finished.wait_while(locked(&self.jobs), |j| j.done.len() < j.all).unwrap_or_else(PoisonError::into_inner);
        jobs.done.sort_unstable_by_key(|d| d.entry);
        jobs.done.drain(..).collect()
    }

    /// The life of a worker.
    fn work(&self) {
        let mut rows = RowSampler::default();
        loop {
            let mut jobs = self.posted.wait_while(locked(&self.jobs), |j| j.open.is_empty() && !j.closed).unwrap_or_else(PoisonError::into_inner);
            let Some(job) = jobs.open.pop_front() else { return };
            drop(jobs);
            self.finish(job.run(&mut rows));
        }
    }
}

impl Job {
    /// With it goes its share of the logits, before anybody knows that it is done: the next ones are read into the
    /// same memory.
    fn run(mut self, rows: &mut RowSampler) -> Done {
        let drawn = catch_unwind(AssertUnwindSafe(|| {
            let mut e = Entry { first: self.first, ctl: &self.ctl, drawing: self.lent.drawing() };
            self.logits.draw(rows, &mut e)
        }));
        Done { entry: self.entry, lent: self.lent, drawn }
    }
}

impl Lent {
    fn empty() -> Lent {
        Lent {
            req: GenerateRequest::greedy(vec![], 0),
            sampler: Box::new(GraphSampler),
            constraint: None,
            masks: vec![],
            emitted: vec![],
            coupled: Coupled::default(),
        }
    }

    fn drawing(&mut self) -> Drawing<'_> {
        let Lent { req, sampler, constraint, masks, emitted, coupled } = self;
        Drawing { req, sampler, constraint, masks, emitted, coupled }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::ThreadId;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::ids::Position;
    use crate::numerics::uniform_at;
    use crate::sampler::{History, HostSampler, LogitRows, Sampled, SamplerSite, SamplingParams};

    /// More tokens than the sampler sorts, so that every one of its ways is taken.
    const VOCAB: usize = 6_000;
    const STOP: TokenId = 11;

    /// A request, and its control block for the next step.
    type Request = (Lent, SpkStepCtl);

    fn request(sampling: SamplingParams, logprobs: Option<u8>, sampler: Option<Box<dyn Sampler>>) -> Request {
        let req = GenerateRequest { sampling, logprobs, ..GenerateRequest::greedy(vec![1, 2, 3, 2], 64) };
        let mut sampler =
            sampler.unwrap_or_else(|| if GraphSampler.supports(&req.sampling, logprobs) { Box::new(GraphSampler) } else { Box::new(HostSampler::default()) });
        let mut ctl = SpkStepCtl { position: 3, n_stop_ids: 1, ..Default::default() };
        ctl.stop_ids[0] = STOP;
        sampler.configure(&req.sampling, &mut ctl);
        (Lent { req, sampler, ..Lent::empty() }, ctl)
    }

    /// Two that K14 samples, one for every reason to sample on the host, and some with several.
    fn kinds() -> Vec<(SamplingParams, Option<u8>)> {
        let greedy = SamplingParams::greedy;
        let usual = || SamplingParams { temperature: 0.8, min_p: 0.02, seed: 7, ..greedy() };
        vec![
            (greedy(), None),
            (SamplingParams { top_p: 0.9, top_k: 40, ..usual() }, None),
            (greedy(), Some(0)),
            (usual(), Some(5)),
            (SamplingParams { logit_bias: vec![(17, 9.0), (40, -5.0)], ..usual() }, None),
            (SamplingParams { presence_penalty: 1.5, ..usual() }, None),
            (SamplingParams { frequency_penalty: 0.6, ..greedy() }, Some(3)),
            (SamplingParams { repetition_penalty: 1.3, ..usual() }, None),
            (SamplingParams { temperature: 1.7, ..usual() }, None),
            (SamplingParams { min_p: 0.001, ..usual() }, None),
            (SamplingParams { min_p: 0.0, temperature: 1.0, ..usual() }, None),
            (SamplingParams { min_p: 0.0, top_p: 0.8, ..usual() }, Some(20)),
            (SamplingParams { min_p: 0.0, temperature: 1.4, repetition_penalty: 1.1, logit_bias: vec![(3, 2.0)], ..usual() }, Some(1)),
        ]
    }

    /// Allows so many tokens yet, and none that three divides.
    #[derive(Debug, Clone)]
    struct NoThirds(usize);

    impl Constraint for NoThirds {
        fn masks(&mut self, drafts: &[TokenId], masks: &mut [u64]) {
            let words = masks.len() / (drafts.len() + 1);
            for mask in masks.chunks_exact_mut(words).take(self.0) {
                (0..VOCAB).filter(|t| t % 3 > 0).for_each(|t| mask[t / 64] |= 1 << (t % 64));
            }
        }
        fn draft(&mut self, drafts: &mut [TokenId], len: usize) -> usize {
            drafts[..len].iter().take(self.0).take_while(|&t| t % 3 > 0).count()
        }
        fn commit(&mut self, emitted: &[TokenId]) {
            self.0 -= emitted.len();
        }
        fn boxed(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
    }

    /// Every kind of request twice, the second time with a constraint.
    fn requests() -> Vec<Request> {
        let of = |(i, (sampling, logprobs)): (usize, (SamplingParams, Option<u8>))| {
            let (mut lent, ctl) = request(sampling, logprobs, None);
            lent.constraint = (i % 2 == 1).then(|| Box::new(NoThirds(9 + i)) as Box<dyn Constraint>);
            (lent, ctl)
        };
        kinds().into_iter().flat_map(|k| [k.clone(), k]).enumerate().map(of).collect()
    }

    /// Logits for `rows` rows, in each of which one token stands out: its number too.
    fn logits(seed: u64, rows: usize) -> (Arc<Logits>, Vec<TokenId>) {
        let mut data: Vec<f32> = (0..rows * VOCAB).map(|i| 8.0 * uniform_at(seed, i as Position)).collect();
        let likely: Vec<TokenId> = (0..rows).map(|r| (uniform_at(!seed, r as Position) * 60.0) as TokenId).collect();
        likely.iter().enumerate().for_each(|(r, &t)| data[r * VOCAB + t as usize] = 12.0);
        (Arc::new(Logits { data, vocab: VOCAB }), likely)
    }

    fn draw(workers: &mut Workers, logits: &Arc<Logits>, requests: &mut [Request], window: usize) -> SmallVec<[Drawn; MAX_STEP_BATCH as usize]> {
        let entries = requests.iter_mut().enumerate().map(|(b, (lent, ctl))| Entry { first: b * window, ctl, drawing: lent.drawing() });
        workers.draw(logits, &mut RowSampler::default(), &mut entries.collect::<Vec<_>>())
    }

    /// What was found, in words: a number that is printed this way is the only one that reads like it.
    fn in_words(d: &Drawn) -> String {
        format!("{:?} {} {} {:?}", d.path.tokens, d.path.dead_end, d.path.redrawn, d.logprobs)
    }

    /// Fourteen steps of all requests, with windows of one to four rows, by each of `workers` in turn: what every step
    /// found, and the texts.
    fn said(workers: &mut [Workers]) -> (Vec<Vec<String>>, Vec<Vec<TokenId>>) {
        let mut requests = requests();
        let mut found = vec![];
        for step in 0..14 {
            let window = 1 + step % 4;
            let (logits, likely) = logits(step as u64, requests.len() * window);
            for (b, (_, ctl)) in requests.iter_mut().enumerate() {
                // Drafts that are often right. Some windows have fewer than the longest.
                ctl.k_drafts = (window as u32 - 1).min(3 - b as u32 % 3);
                ctl.window_ids[1..window].copy_from_slice(&likely[b * window..][..window - 1]);
                ctl.window_ids[2] += u32::from((step + b) % 5 == 0);
            }
            let by = step % workers.len();
            let drawn = draw(&mut workers[by], &logits, &mut requests, window);
            assert_eq!(Arc::strong_count(&logits), 1, "nobody keeps the logits");
            for (d, (lent, ctl)) in drawn.iter().zip(&mut requests) {
                // The step commits what it emits.
                lent.emitted.extend_from_slice(&d.path.tokens);
                lent.constraint.iter_mut().for_each(|c| c.commit(&d.path.tokens));
                lent.masks.clear();
                ctl.position += d.path.tokens.len() as u64;
            }
            found.push(drawn.iter().map(in_words).collect());
        }
        (found, requests.into_iter().map(|(lent, _)| lent.emitted).collect())
    }

    #[test]
    fn several_threads_find_what_one_finds() {
        let by = |most: &[usize]| said(&mut most.iter().map(|&n| Workers::up_to(n)).collect::<Vec<_>>());
        let alone = by(&[0]);
        // Among all that there is a window that was kept to its end, a token that was drawn again and a text that ended.
        let has = |what: &dyn Fn(&str) -> bool| alone.0.iter().flatten().any(|d| what(d));
        assert!(has(&|d| d.split(']').next().unwrap().matches(',').count() == 3) && has(&|d| d.contains("] true ")) && has(&|d| d.contains("] false 1 ")));
        assert!(alone.1.iter().all(|text| text.len() > 8), "{:?}", alone.1);
        for most in [&[3][..], &[1], &[8]] {
            assert_eq!(by(most), alone, "with {most:?} workers");
        }
        // Whoever has drawn the last step: nothing of a request stays with a thread.
        for most in [[0, 3], [3, 0], [1, 5]] {
            assert_eq!(by(&most), alone, "by {most:?} workers in turn");
        }
    }

    /// Draws the token 1, by whatever `with` does first.
    struct Then<F>(F);

    impl<F: FnMut() + Send> Sampler for Then<F> {
        fn supports(&self, _: &SamplingParams, _: Option<u8>) -> bool {
            true
        }
        fn site(&self) -> SamplerSite {
            SamplerSite::Host
        }
        fn configure(&mut self, _: &SamplingParams, _: &mut SpkStepCtl) {}
        fn sample(&mut self, _: LogitRows<'_>, _: &[Position], _: History<'_>) -> SmallVec<[Sampled; 4]> {
            (self.0)();
            SmallVec::from_slice(&[Sampled { token: 1, logprob: 0.0 }])
        }
        fn token_among(&mut self, _: &[f32], _: &[u64], _: Position, _: History<'_>) -> Option<TokenId> {
            unreachable!("there is no constraint")
        }
    }

    fn then(first: impl FnMut() + Send + 'static) -> Request {
        request(SamplingParams::greedy(), None, Some(Box::new(Then(first))))
    }

    #[test]
    fn a_prompt_length_alone_does_not_authorize_skipping_draws() {
        let logits = logits(1, 2).0;
        let mut workers = Workers::up_to(0);
        let mut draw_one = |(mut lent, mut ctl): Request, rows, constraint: Box<dyn Constraint>| {
            lent.req.logprobs = Some(1);
            lent.req.dictated = 1;
            lent.req.max_new_tokens = 1;
            lent.constraint = Some(constraint);
            ctl.rows = rows;
            draw(&mut workers, &logits, &mut [(lent, ctl)], 2).pop().unwrap().path
        };
        let host = || request(SamplingParams::greedy(), Some(1), None);
        assert!(draw_one(host(), 1, Box::new(NoThirds(0))).dead_end);
        let text = |id| Box::new(crate::engine::Dictation::of(&[id]));
        assert_eq!(draw_one(host(), 2, text(100)).redrawn, 1, "padded window");
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let custom = then(move || {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(draw_one(custom, 1, text(1)).tokens[..], [1]);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn dictated_scoring_is_local_to_each_batch_entry() {
        // Eligible, continuation, no scores, inconsistent length, and eligible with no alternatives.
        let cases = [(100, Some(3), 1, 1), (101, Some(3), 2, 1), (102, None, 1, 1), (103, Some(3), 1, 2), (104, Some(0), 1, 1)];
        let logits = logits(1, cases.len()).0;
        let mut batch = cases.map(|(id, top, budget, len)| {
            // Even the request without scores uses the host. An ordinary draw picks 0.
            let sampling = SamplingParams { logit_bias: vec![(0, 20.0)], ..SamplingParams::greedy() };
            let (mut lent, mut ctl) = request(sampling, top, None);
            lent.req.dictated = 1;
            lent.req.max_new_tokens = budget;
            lent.constraint = Some(Box::new(crate::engine::Dictation::of(&[id, id + 1][..len])));
            ctl.rows = 1;
            (lent, ctl)
        });
        let drawn = draw(&mut Workers::up_to(3), &logits, &mut batch, 1);
        assert_eq!(drawn.len(), cases.len());
        for (i, (d, (id, top, budget, len))) in drawn.iter().zip(cases).enumerate() {
            let fallback = u64::from(top.is_none() || budget != 1 || len != 1);
            assert!(!d.path.dead_end);
            assert_eq!(d.path.tokens[..], [id]);
            assert_eq!((d.path.redrawn, d.path.asked.masks), (fallback, fallback));
            assert_eq!(d.logprobs.is_some(), top.is_some());
            if let Some(n) = top {
                let rows = d.logprobs.as_ref().unwrap();
                let (p, best) = crate::sampler::model_logprobs(&logits.data[i * VOCAB..][..VOCAB], id, n as usize);
                assert_eq!((rows.len(), rows[0].token, rows[0].logprob.to_bits()), (1, id, p.to_bits()));
                let bits = |pairs: &[(TokenId, f32)]| pairs.iter().map(|&(t, p)| (t, p.to_bits())).collect::<Vec<_>>();
                assert_eq!(bits(&rows[0].top), bits(&best));
            }
        }
    }

    #[test]
    fn as_many_draw_at_a_time_as_there_are_threads() {
        // Four that are drawn once all four are being drawn.
        let begun = Arc::new(AtomicUsize::new(0));
        let meet = || {
            let begun = begun.clone();
            then(move || {
                begun.fetch_add(1, Ordering::SeqCst);
                let t = Instant::now();
                while begun.load(Ordering::SeqCst) < 4 {
                    assert!(t.elapsed() < Duration::from_secs(20), "the others are not drawn meanwhile");
                    std::thread::yield_now();
                }
            })
        };
        let mut requests = [meet(), meet(), meet(), meet()];
        let drawn = draw(&mut Workers::up_to(3), &logits(1, 4).0, &mut requests, 1);
        assert!(drawn.iter().all(|d| d.path.tokens[..] == [1]));
    }

    #[test]
    fn an_entry_that_is_alone_is_drawn_where_it_is() {
        // And so are two that take equally long.
        let mut workers = Workers::up_to(3);
        let mut threads_after = |n: usize| {
            let by: Arc<Mutex<Vec<ThreadId>>> = Arc::default();
            let note = || {
                let by = by.clone();
                then(move || by.lock().unwrap().push(std::thread::current().id()))
            };
            let mut requests: Vec<Request> = (0..n).map(|_| note()).collect();
            assert_eq!(draw(&mut workers, &logits(1, n).0, &mut requests, 1).len(), n);
            let by = by.lock().unwrap();
            assert!(by.len() == n && (n > 2 || by.iter().all(|&t| t == std::thread::current().id())));
            workers.threads.len()
        };
        // They come when somebody needs them, and stay.
        assert_eq!([0, 1, 2, 3, 1, 9, 2, 1].map(&mut threads_after), [0, 0, 0, 2, 2, 3, 3, 3]);
        assert!(Workers::new().threads.is_empty() && Workers::new().most <= WORKERS);
    }

    /// Has one worker and the engine's thread draw entries of these weights: `true` for each that the worker drew, in
    /// the order in which they were drawn. The engine's thread is not done with its first one before the worker has
    /// drawn all that it can have.
    fn drawn_by(weights: &[usize], for_the_worker: usize) -> Vec<(usize, bool)> {
        let (engine, begun) = (std::thread::current().id(), Instant::now());
        let by: Arc<Mutex<Vec<(usize, bool)>>> = Arc::default();
        let note = |&weight: &usize| {
            let by = by.clone();
            let mut r = then(move || {
                let worker = std::thread::current().id() != engine;
                while !worker && by.lock().unwrap().len() < for_the_worker {
                    assert!(begun.elapsed() < Duration::from_secs(20), "the worker leaves entries to the engine's thread");
                    std::thread::yield_now();
                }
                by.lock().unwrap().push((weight, worker));
            });
            // Some have log-probabilities to be found, and windows of several rows.
            let rows = (1..=3).find(|rows| [1, 13].map(|w| w * rows).contains(&weight)).expect("a weight there is");
            (r.0.req.logprobs, r.1.k_drafts) = ((weight / rows > 1).then_some(0), rows as u32 - 1);
            assert_eq!(Entry { first: 0, ctl: &r.1, drawing: r.0.drawing() }.weight(), weight);
            r
        };
        let mut requests: Vec<Request> = weights.iter().map(note).collect();
        draw(&mut Workers::up_to(1), &logits(1, 3 * weights.len()).0, &mut requests, 3);
        let by = by.lock().unwrap().clone();
        by
    }

    #[test]
    fn whoever_is_free_takes_what_takes_longest_but_for_what_a_slow_worker_would_have_too_late() {
        // One that takes longer than all others together.
        assert_eq!(drawn_by(&[1, 2, 39, 1, 3], 4), [(3, true), (2, true), (1, true), (1, true), (39, false)]);
        // Two such, neither of which a slow worker would have done in time, and three, of which it may have all but one.
        assert_eq!(drawn_by(&[13, 1, 13, 1], 2), [(1, true), (1, true), (13, false), (13, false)]);
        assert_eq!(drawn_by(&[13, 13, 13], 2), [(13, true), (13, true), (13, false)]);
        assert_eq!(drawn_by(&[13, 2, 26, 13, 39, 13], 5), [(26, true), (13, true), (13, true), (13, true), (2, true), (39, false)]);
        assert_eq!(drawn_by(&[13, 13], 0), [(13, false), (13, false)]);
    }

    #[test]
    fn how_long_an_entry_takes_depends_on_what_its_request_asks_for() {
        let weight = |temperature, min_p, logprobs, k| {
            let (mut lent, mut ctl) = request(SamplingParams { temperature, min_p, ..SamplingParams::greedy() }, logprobs, None);
            ctl.k_drafts = k;
            Entry { first: 0, ctl: &ctl, drawing: lent.drawing() }.weight()
        };
        assert_eq!([weight(0.0, 0.0, None, 0), weight(0.7, 0.01, None, 0), weight(0.7, 0.01, None, 2)], [1, 1, 3]);
        assert_eq!([weight(0.0, 0.0, Some(0), 0), weight(0.7, 0.0, None, 0), weight(0.7, 0.0, Some(5), 0), weight(0.7, 0.0, Some(5), 1)], [13, 20, 32, 64]);
    }

    #[test]
    fn a_panic_goes_on_where_the_engine_waits_and_everybody_has_what_is_theirs() {
        for most in [0, 1, 3] {
            let mut workers = Workers::up_to(most);
            let mut requests: Vec<Request> = (0..6).map(|_| then(|| ())).collect();
            requests[2] = then(|| panic!("the third"));
            requests[4] = then(|| panic!("the fifth"));
            for (i, (lent, _)) in requests.iter_mut().enumerate() {
                (lent.emitted, lent.masks, lent.constraint) = (vec![i as TokenId], vec![i as u64], None);
            }
            let logits = logits(1, 6).0;
            let panicked = catch_unwind(AssertUnwindSafe(|| draw(&mut workers, &logits, &mut requests, 1))).err().expect("it panics");
            assert_eq!(panicked.downcast_ref::<&str>(), Some(&"the third"), "the first one, whoever came first");
            for (i, (lent, _)) in requests.iter().enumerate() {
                assert_eq!((&lent.req.prompt[..], &lent.emitted[..], &lent.masks[..]), (&[1, 2, 3, 2][..], &[i as TokenId][..], &[i as u64][..]));
                assert_eq!(lent.sampler.site(), SamplerSite::Host);
            }
            // And the workers are there for the next step.
            (requests[2], requests[4]) = (then(|| ()), then(|| ()));
            assert_eq!(draw(&mut workers, &logits, &mut requests, 1).len(), 6);
            assert_eq!((workers.threads.len(), Arc::strong_count(&logits)), (most, 1));
        }
    }

    #[test]
    fn nobody_is_left_behind() {
        let alive = |workers: &Workers| Arc::downgrade(&workers.board);
        // With one that is dropped a moment after its threads were made, or after some steps.
        for steps in [0, 1, 1, 1, 20] {
            let mut workers = Workers::up_to(3);
            for _ in 0..steps {
                draw(&mut workers, &logits(1, 4).0, &mut [(); 4].map(|()| then(|| ())), 1);
            }
            let board = alive(&workers);
            assert_eq!(board.strong_count(), if steps > 0 { 4 } else { 1 }, "every thread has its share of the board");
            drop(workers);
            assert_eq!(board.strong_count(), 0, "after {steps} steps: every thread has ended");
        }
        // And with one whose engine panics.
        let mut left = None;
        let engine = catch_unwind(AssertUnwindSafe(|| {
            let mut workers = Workers::up_to(3);
            left = Some(alive(&workers));
            draw(&mut workers, &logits(1, 4).0, &mut [(); 4].map(|()| then(|| panic!("a sampler"))), 1);
        }));
        assert!(engine.is_err() && left.unwrap().strong_count() == 0);
    }
}

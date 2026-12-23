//! Prompts whose answers are known, and what a wrong one means.
//!
//! The start compares the device's copy of the weights with the checksums of the artifact. That does not show a
//! kernel that computes something else on this machine, or memory that changes under a server which has run for
//! weeks. The tokens do. So the engine is asked, among the requests of everybody else, for answers that a healthy
//! one has given before, and a single wrong token condemns the server ([`Guard::condemn`]).
//!
//! It is asked now and then, and at once when a request has ended in a numeric fault ([`Guard::check_after_faults`]):
//! the engine knows whose logits were not numbers, but not whether that was the prompt or the device.
//!
//! What was computed since the last check that passed is in doubt from then on. A cache that outlives the process
//! has to give it up, or the next server continues from it: `mark` of [`Guard::with_known_answers`] says how far
//! that cache is, and [`Guard::trusted`] how far it had come when the engine was last known to be right.
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Generation};
use sparkplug_core::ids::TokenId;
use sparkplug_core::state::CachePolicy;
use sparkplug_core::{EngineError, Rejected};

use crate::guard::Whose;
use crate::Guard;

/// A prompt, and the tokens a healthy engine continues it with when it always takes the likeliest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnownAnswer {
    /// What the log calls it.
    pub name: String,
    pub prompt: Vec<TokenId>,
    pub tokens: Vec<TokenId>,
}

/// What came of a self-check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Checked {
    /// Every answer was the known one.
    Passed { prompts: usize, tokens: usize, took: Duration },
    /// One was not: which prompt, and where. The server is condemned.
    Wrong(String),
    /// The engine takes no requests any more, or has ended these before their time.
    NotRun,
}

type Mark = Box<dyn Fn() -> Option<u64> + Send + Sync>;

/// The self-check of a [`Guard`]; without known answers it has nothing to ask.
#[derive(Default)]
pub(crate) struct SelfCheck {
    known: Vec<KnownAnswer>,
    mark: Option<Mark>,
    trusted: Mutex<Option<u64>>,
    /// One check at a time.
    turn: tokio::sync::Mutex<()>,
    passed: AtomicU64,
    wrong: AtomicU64,
    /// How many of the engine's numeric faults have been looked into ([`Guard::check_after_faults`]).
    faults: AtomicU64,
    /// When one last passed, in seconds since 1970, and the microseconds it took.
    last_pass: AtomicU64,
    took: AtomicU64,
}

/// The self-checks so far, for `/metrics`.
pub(crate) struct Tally {
    pub prompts: usize,
    pub passed: u64,
    pub wrong: u64,
    pub last_pass: u64,
    pub took: Duration,
}

/// Until a check asks again for a place in the queue.
const NO_PLACE_PAUSE: Duration = Duration::from_millis(100);

impl SelfCheck {
    pub(crate) fn new(known: Vec<KnownAnswer>, mark: Mark) -> SelfCheck {
        SelfCheck { known, trusted: Mutex::new(mark()), mark: Some(mark), ..SelfCheck::default() }
    }

    pub(crate) fn tally(&self) -> Tally {
        Tally {
            prompts: self.known.len(),
            passed: self.passed.load(Relaxed),
            wrong: self.wrong.load(Relaxed),
            last_pass: self.last_pass.load(Relaxed),
            took: Duration::from_micros(self.took.load(Relaxed)),
        }
    }

    pub(crate) fn trusted(&self) -> Option<u64> {
        *self.trusted.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn run(&self, guard: &Guard, at_once: usize) -> Checked {
        let _turn = self.turn.lock().await;
        // Before the first prompt: what is computed while the check runs is for the next one to vouch for.
        let mark = self.mark.as_ref().and_then(|mark| mark());
        let began = Instant::now();
        for some in self.known.chunks(at_once.max(1)) {
            let mut asked = Vec::with_capacity(some.len());
            for known in some {
                match ask(guard, known).await {
                    Some(answer) => asked.push((known, answer)),
                    None => return Checked::NotRun,
                }
            }
            for (known, answer) in asked {
                match compare(known, answer).await {
                    Ok(()) => {}
                    Err(Some(how)) => {
                        self.wrong.fetch_add(1, Relaxed);
                        tracing::error!(prompt = known.name, "self-check: the answer to the prompt {:?} is wrong: {how}", known.name);
                        return Checked::Wrong(format!("the answer to the prompt {:?} is wrong: {how}", known.name));
                    }
                    Err(None) => return Checked::NotRun,
                }
            }
        }
        let took = began.elapsed();
        *self.trusted.lock().unwrap_or_else(PoisonError::into_inner) = mark;
        self.passed.fetch_add(1, Relaxed);
        self.last_pass.store(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs()), Relaxed);
        self.took.store(took.as_micros() as u64, Relaxed);
        let (prompts, tokens) = (self.known.len(), self.known.iter().map(|k| k.tokens.len()).sum());
        tracing::info!("self-check passed: {prompts} prompts, {tokens} tokens in {:.2} s", took.as_secs_f64());
        Checked::Passed { prompts, tokens, took }
    }
}

/// Puts the prompt to the engine as a client would, except that nothing of it is taken from the prefix cache or
/// left there, and that a machine short of memory does not refuse it: that is where wrong answers come from, and
/// a check takes little. `None` if the engine takes no requests.
async fn ask(guard: &Guard, known: &KnownAnswer) -> Option<Generation> {
    let greedy = GenerateRequest::greedy(known.prompt.clone(), known.tokens.len() as u32);
    let request = GenerateRequest { cache: CachePolicy::Bypass, ignore_eos: true, ..greedy };
    loop {
        match guard.start(request.clone(), Whose::SelfCheck) {
            Ok(answer) => return Some(answer),
            // The server is busy. Others were there before.
            Err(Rejected::QueueFull) => tokio::time::sleep(NO_PLACE_PAUSE).await,
            Err(_) => return None,
        }
    }
}

/// Reads an answer for as long as it is the known one: `Err` with how it differs, or with nothing if the engine
/// did not finish it.
async fn compare(known: &KnownAnswer, mut answer: Generation) -> Result<(), Option<String>> {
    let (all, mut read) = (known.tokens.len(), 0);
    while let Some(event) = answer.events.recv().await {
        match event {
            Event::Started { .. } => {}
            Event::Tokens { ids, .. } => {
                for id in ids {
                    match known.tokens.get(read) {
                        Some(&expected) if expected == id => read += 1,
                        Some(expected) => return Err(Some(format!("token {} of {all} is {id} instead of {expected}", read + 1))),
                        None => return Err(Some(format!("it goes on after its {all} tokens"))),
                    }
                }
            }
            // A healthy engine had numbers for all of it.
            Event::Failed(EngineError::Numeric(why)) => return Err(Some(format!("it ends after {read} of {all} tokens: {why}"))),
            Event::Finished { reason: FinishReason::Cancelled, .. } | Event::Failed(_) => return Err(None),
            Event::Finished { .. } if read < all => return Err(Some(format!("it ends after {read} of {all} tokens"))),
            Event::Finished { .. } => return Ok(()),
        }
    }
    Err(None)
}

impl Guard {
    /// How many prompts the server knows the answers of.
    pub fn known_answers(&self) -> usize {
        self.check().known.len()
    }

    /// Asks the engine for every known answer, `at_once` of them at a time, and condemns the server at the first
    /// that is wrong. Only one check runs at a time; another one waits for it.
    pub async fn self_check(&self, at_once: usize) -> Checked {
        let checked = self.check().run(self, at_once).await;
        if let Checked::Wrong(how) = &checked {
            self.condemn(format!("the self-check failed: {how}"));
        }
        checked
    }

    /// A self-check every `interval`, one prompt after the other, for as long as somebody waits for this.
    pub async fn check_every(&self, interval: Duration) -> Infallible {
        loop {
            tokio::time::sleep(interval).await;
            if self.self_check(1).await == Checked::NotRun {
                tracing::warn!("self-check: not run, the engine did not get to the end of the answers");
            }
        }
    }

    /// A self-check as soon as a request has ended in a numeric fault ([`Engine::numeric_faults`]), for as long as
    /// somebody waits for this. The engine goes on with the others, whose answers may be wrong too: so all the prompts
    /// at once. Without known answers nobody can tell, and the fault is only written down.
    ///
    /// Whoever waits for this again begins with the faults that no check has got to the end of.
    ///
    /// [`Engine::numeric_faults`]: sparkplug_core::Engine::numeric_faults
    pub async fn check_after_faults(&self) -> Infallible {
        let looked_into = &self.check().faults;
        loop {
            let faults = self.engine().numeric_faults(looked_into.load(Relaxed)).await;
            let what = "the logits of a request were not numbers; it was ended, and the others go on";
            if self.known_answers() == 0 {
                tracing::error!(numeric_faults = faults, "{what}. Without known answers (--self-check) nobody can tell whether theirs are right");
            } else {
                tracing::error!(numeric_faults = faults, "{what}. Now a self-check");
                match self.self_check(usize::MAX).await {
                    Checked::Passed { .. } => {}
                    // The server is condemned: there is nothing more to find out.
                    Checked::Wrong(_) => std::future::pending().await,
                    Checked::NotRun => tracing::warn!("self-check: not run, the engine did not get to the end of the answers"),
                }
            }
            looked_into.store(faults, Relaxed);
        }
    }

    /// Whether a request has ended in a numeric fault, and the self-check that is due since then is not over.
    pub fn owes_a_check(&self) -> bool {
        self.known_answers() > 0 && self.engine().stats().numeric_faults > self.check().faults.load(Relaxed)
    }

    /// Whether a self-check has found a wrong answer. What the engine has computed since [`Guard::trusted`] is
    /// not to be used by anybody.
    pub fn is_wrong(&self) -> bool {
        self.check().tally().wrong > 0
    }

    /// What `mark` said at the beginning of the last self-check that passed; as long as none has, what it said
    /// when the guard was made. What was computed before that is right.
    pub fn trusted(&self) -> Option<u64> {
        self.check().trusted()
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_core::engine::request::Usage;
    use sparkplug_core::engine::Timings;
    use sparkplug_core::testing::scripted_generation;

    use super::*;

    fn known(tokens: &[TokenId]) -> KnownAnswer {
        KnownAnswer { name: "counting".into(), prompt: vec![1, 2], tokens: tokens.to_vec() }
    }

    fn tokens(ids: &[TokenId]) -> Event {
        Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None }
    }

    fn end(reason: FinishReason) -> Event {
        Event::Finished { reason, usage: Usage::default(), timings: Timings::default() }
    }

    async fn says(expected: &[TokenId], events: Vec<Event>) -> Result<(), Option<String>> {
        let (answer, engine) = scripted_generation(1, events.len().max(1));
        for e in events {
            engine.events.try_send(e).unwrap();
        }
        drop(engine);
        compare(&known(expected), answer).await
    }

    #[tokio::test]
    async fn an_answer_is_right_only_if_every_token_is() {
        let length = || end(FinishReason::Length);
        let wrong = |how: &str| Err(Some(how.to_owned()));
        assert_eq!(says(&[5, 6, 7], vec![tokens(&[5]), tokens(&[6, 7]), length()]).await, Ok(()));
        assert_eq!(says(&[5, 6, 7], vec![tokens(&[5]), tokens(&[6, 8]), length()]).await, wrong("token 3 of 3 is 8 instead of 7"));
        assert_eq!(says(&[5, 6, 7], vec![tokens(&[5]), tokens(&[6]), end(FinishReason::Stop)]).await, wrong("it ends after 2 of 3 tokens"));
        assert_eq!(says(&[5], vec![tokens(&[5, 6]), length()]).await, wrong("it goes on after its 1 tokens"));
        // The first wrong token is enough, whatever becomes of the rest.
        assert_eq!(says(&[5, 6], vec![tokens(&[4])]).await, wrong("token 1 of 2 is 4 instead of 5"));
    }

    /// Its prompt had numbers when the answer was written down.
    #[tokio::test]
    async fn an_answer_that_ends_in_a_numeric_fault_is_wrong() {
        let not_numbers = || Event::Failed(EngineError::Numeric("non-finite logits".into()));
        let wrong = |after: usize| Err(Some(format!("it ends after {after} of 3 tokens: non-finite logits")));
        assert_eq!(says(&[5, 6, 7], vec![not_numbers()]).await, wrong(0));
        assert_eq!(says(&[5, 6, 7], vec![tokens(&[5, 6]), not_numbers()]).await, wrong(2));
    }

    #[tokio::test]
    async fn an_answer_that_breaks_off_says_nothing_about_the_engine() {
        for last in [Some(end(FinishReason::Cancelled)), Some(Event::Failed(EngineError::Device("x".into()))), None] {
            let events = [tokens(&[5])].into_iter().chain(last).collect();
            assert_eq!(says(&[5, 6], events).await, Err(None));
        }
    }
}

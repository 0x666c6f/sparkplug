//! Gate G-K3 (ADR-008) at seam S1: an engine that was stopped and opened again on the same
//! directory goes on where it was, and generates what an engine that never stopped generates.
//!
//! The real engine on the tiny fixture, the reference backend, and real files. The engine that never
//! stopped has no SSD prefix cache and serves the same requests in the same order. The two are
//! compared by the tokens they emit and by the bits of their log-probabilities: one wrong bit in a
//! KV row rarely changes a token of this model, but it does change those.
//!
//! The engine writes to the drive by itself, while it is idle and when it shuts down. One test does
//! that in its place, to stop after every single unit of it.
#![cfg(unix)]

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use sparkplug_core::arch::{Fp8Class, PrefillFp8};
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::{floor64, RecipeId, TokenId};
use sparkplug_core::testing::{SharedBackend, SharedPool};
use sparkplug_core::{Backend, HostStatePool, ModelArch, PoolConfig, SamplingParams, StatePool};
use sparkplug_format::fixture::wide;
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;
use sparkplug_ssd_cache::pool::{namespace, this_build};
use sparkplug_ssd_cache::{SsdCacheConfig, SsdPoolStats, SsdStatePool};

/// The model with matrices that `--prefill-fp8` computes on the tensor cores: the tiny ones have too few rows.
const WIDE: u64 = 2;

/// The bytes of a tiny artifact, converted once per test binary. Two seeds are two models of one
/// architecture.
fn artifact(seed: u64) -> &'static [u8] {
    static SEEDS: [OnceLock<Vec<u8>>; 3] = [const { OnceLock::new() }; 3];
    SEEDS[seed as usize].get_or_init(|| {
        if seed == WIDE {
            return wide::artifact(&wide::fp8_edge(), RecipeId::W25_INT4_MXFP8, 7).unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = sparkplug_format::fixture::build_artifact(dir.path(), 7 + seed, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(&report.output).unwrap()
    })
}

type Pool = SharedPool<SsdStatePool<HostStatePool>>;

/// One life of an engine: from its start to its stop.
struct Life {
    engine: Engine,
    backend: SharedBackend,
    /// `None` for the engine without an SSD prefix cache.
    ssd: Option<Pool>,
}

impl Life {
    /// Opens the engine, with the SSD prefix cache in `dir` if there is one.
    fn start(seed: u64, slots: u32, dir: Option<&Path>) -> Life {
        Life::open(seed, slots, dir, false, PrefillFp8::NONE)
    }

    /// Opens an engine that leaves its idle work to [`Life::idle_once`].
    fn start_by_hand(dir: &Path) -> Life {
        Life::open(0, 1, Some(dir), true, PrefillFp8::NONE)
    }

    /// Opens the wide model with these classes of matrices under `--prefill-fp8`.
    fn start_fp8(classes: PrefillFp8, dir: Option<&Path>) -> Life {
        Life::open(WIDE, 1, dir, false, classes)
    }

    fn open(seed: u64, slots: u32, dir: Option<&Path>, by_hand: bool, prefill_fp8: PrefillFp8) -> Life {
        let weights = Arc::new(MemStore::from_bytes(artifact(seed)).unwrap());
        let router = RouterConfig::default();
        let arch = arch_from_store(weights.as_ref(), &router).unwrap();
        let geometry = arch.state_geometry();
        let mut backend = SharedBackend::new();
        let cfg = EngineConfig { max_context: 1024, queue_capacity: 8, default_k: 0, prefill_fp8, ..Default::default() };
        let pool = PoolConfig { slots, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 };
        let ram = HostStatePool::new(geometry, pool, &mut backend).unwrap();
        let (pool, ssd): (Box<dyn StatePool>, _) = match dir {
            None => (Box::new(ram), None),
            Some(dir) => {
                let a = weights.artifact();
                static BUILD: OnceLock<String> = OnceLock::new();
                let build = BUILD.get_or_init(|| this_build().unwrap());
                let ns = namespace(a.header.uuid, a.arch(), a.recipe(), &geometry, backend.caps(), build, &router, prefill_fp8).unwrap();
                let cfg = SsdCacheConfig {
                    idle_delay: Duration::ZERO,
                    segment_bytes: 16 << 20,
                    chunk_bytes: 1 << 20,
                    // The test is about restarts, not about how full the drive is it runs on.
                    min_free_bytes: 0,
                    ..Default::default()
                };
                let (pool, report) = SsdStatePool::open(ram, dir, &ns, cfg).unwrap();
                assert!(report.is_some(), "the fixture has GDP state");
                let pool = SharedPool::new(pool);
                let pool = if by_hand { pool.on_idle(Box::new(|_, _| None)) } else { pool };
                (Box::new(pool.clone()), Some(pool))
            }
        };
        let engine = Engine::open(cfg, EngineParts { arch, weights, backend: Box::new(backend.clone()), pool }).unwrap();
        Life { engine, backend, ssd }
    }

    fn run(&self, request: &GenerateRequest) -> Reply {
        Reply::of(&self.engine.submit(request.clone()).unwrap().collect_blocking())
    }

    /// One unit of what an engine does while it has no request. Whether there is more to do.
    fn idle_once(&self) -> bool {
        let wait = self.ssd.as_ref().unwrap().inner.lock().unwrap().maintain(&mut self.backend.clone());
        std::thread::sleep(wait.unwrap_or_default());
        wait.is_some()
    }

    /// Waits until the engine has saved what it has.
    fn idle(&self) {
        let started = Instant::now();
        while self.stats().unsaved_slots > 0 {
            assert!(started.elapsed() < Duration::from_secs(60), "idle work without end");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn stats(&self) -> SsdPoolStats {
        self.ssd.as_ref().unwrap().inner.lock().unwrap().monitor().unwrap().stats().unwrap()
    }

    /// The engine stops as soon as it can. What is not on the drive by now is lost.
    fn stop(self) {}

    /// The engine stops when it has nothing left to do.
    fn shut_down(self) {
        self.engine.shutdown(Duration::from_secs(60)).unwrap();
    }
}

/// What the client of a finished request saw.
struct Reply {
    cached: u64,
    tokens: Vec<TokenId>,
    /// For every token emitted, the bits of its log-probability, then those of the most likely
    /// tokens. Empty if the request did not ask for them.
    logprobs: Vec<Vec<(TokenId, u32)>>,
}

impl Reply {
    fn of(events: &[Event]) -> Reply {
        let mut reply = Reply { cached: 0, tokens: vec![], logprobs: vec![] };
        for event in events {
            match event {
                Event::Started { cached_tokens, .. } => reply.cached = *cached_tokens as u64,
                Event::Tokens { ids, logprobs } => {
                    reply.tokens.extend_from_slice(ids);
                    for l in logprobs.iter().flatten() {
                        reply.logprobs.push([(l.token, l.logprob)].iter().chain(&l.top).map(|&(t, p)| (t, p.to_bits())).collect());
                    }
                }
                Event::Finished { reason, .. } => assert_eq!(*reason, FinishReason::Length),
                Event::Failed(error) => panic!("{error}"),
            }
        }
        assert!(matches!(events.last(), Some(Event::Finished { .. })), "{events:?}");
        reply
    }

    #[track_caller]
    fn assert_same_as(&self, other: &Reply, what: &str) {
        assert_eq!(self.tokens, other.tokens, "{what}: other tokens, resumed at {}", self.cached);
        assert_eq!(self.logprobs, other.logprobs, "{what}: other log-probabilities, resumed at {}", self.cached);
    }
}

/// `n` tokens of stream `id`, none of them special (the fixture's are 0 to 15). Two streams differ
/// from their first token on.
fn stream(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 16 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 496).collect()
}

/// A prompt: BOS and the given parts.
fn prompt_of(parts: &[&[TokenId]]) -> Vec<TokenId> {
    [&[1], &parts.concat()[..]].concat()
}

/// How a request samples and drafts.
#[derive(Clone, Copy, Debug)]
enum Mode {
    /// Token by token, by the host sampler, with log-probabilities.
    Greedy,
    /// The same with a temperature and a seed.
    Sampled,
    /// Two drafts per step, verified by the host sampler, with log-probabilities.
    Drafted,
    /// Two drafts per step, sampled in the graph.
    DraftedInGraph,
}

const MODES: [Mode; 4] = [Mode::Greedy, Mode::Sampled, Mode::Drafted, Mode::DraftedInGraph];

impl Mode {
    /// A request that runs to its token budget, whatever it emits.
    fn request(self, prompt: &[TokenId], n: u32) -> GenerateRequest {
        let sampling = match self {
            Mode::Sampled => SamplingParams { temperature: 0.8, top_p: 0.9, seed: 7, ..SamplingParams::greedy() },
            _ => SamplingParams::greedy(),
        };
        let k = if matches!(self, Mode::Drafted | Mode::DraftedInGraph) { 2 } else { 0 };
        let logprobs = (!matches!(self, Mode::DraftedInGraph)).then_some(5);
        GenerateRequest { sampling, k: Some(k), logprobs, ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) }
    }
}

/// G-K3, as ADR-008 words it: generate; drop the engine; open a new engine on the same directory;
/// the same prompt and a continuation both resume from the drive, and emit exactly the tokens of an
/// engine that never stopped.
#[test]
fn a_restarted_engine_generates_what_one_that_never_stopped_generates() {
    for mode in MODES {
        let dir = tempfile::tempdir().unwrap();
        let never_stopped = Life::start(0, 1, None);
        let start = || Life::start(0, 1, Some(dir.path()));
        let compare = |life: &Life, request: &GenerateRequest, cached: u64, what: &str| {
            let (got, want) = (life.run(request), never_stopped.run(request));
            got.assert_same_as(&want, &format!("{mode:?}, {what}"));
            assert_eq!(got.cached, cached, "{mode:?}, {what}");
            got.tokens
        };

        let prompt = prompt_of(&[&stream(1, 299)]);
        let first = start();
        let answer = compare(&first, &mode.request(&prompt, 60), 0, "the first turn");
        first.shut_down();

        // The same prompt resumes before its last token, which is always computed: there is nothing
        // to prefill.
        let second = start();
        compare(&second, &mode.request(&prompt, 60), 299, "the same prompt");
        assert_eq!(second.stats().restores, 1);
        second.stop();

        // The continuation resumes behind the first prompt, inside the first answer: that much of
        // the state was never computed by a prefill pass.
        let third = start();
        let next = [&prompt[..], &answer, &stream(2, 20)].concat();
        assert_eq!(floor64(prompt.len() as u64 + 59), 320);
        compare(&third, &mode.request(&next, 60), 320, "a continuation");
        assert_eq!(third.stats().restores, 1);
    }
}

/// The KV strips of a request that drafts nothing hold no rows for the MTP block. One that drafts does not
/// resume from them. The other way round there is all that the next request needs.
#[test]
fn a_request_resumes_what_one_with_another_k_left_if_it_is_enough() {
    for (before, after, resumes_at) in [(Mode::Greedy, Mode::Drafted, 0), (Mode::Drafted, Mode::Greedy, 320)] {
        let dir = tempfile::tempdir().unwrap();
        let never_stopped = Life::start(0, 1, None);
        let prompt = prompt_of(&[&stream(1, 299)]);
        let first = Life::start(0, 1, Some(dir.path()));
        let answer = first.run(&before.request(&prompt, 60));
        never_stopped.run(&before.request(&prompt, 60)).assert_same_as(&answer, "the first turn");
        first.shut_down();

        let next = after.request(&[&prompt[..], &answer.tokens, &stream(2, 20)].concat(), 60);
        let got = Life::start(0, 1, Some(dir.path())).run(&next);
        assert_eq!(got.cached, resumes_at, "{before:?}, then {after:?}");
        got.assert_same_as(&never_stopped.run(&next), &format!("{before:?}, then {after:?}"));
    }
}

/// Three conversations that share a system prompt, in three slots, with a restart between any two
/// turns: each goes on from the end of its own last turn, also when all three do so at once. That is
/// the last multiple of 64 tokens of the answer, or the end of the prompt if a short answer has none.
/// A turn with drafts goes on from the last one that had drafts too.
#[test]
fn every_conversation_goes_on_after_every_restart() {
    let dir = tempfile::tempdir().unwrap();
    let never_stopped = Life::start(0, 3, None);
    // Too short for one request to wait until another has read it.
    let system = stream(1, 189);
    let mut prompts: Vec<_> = (0..3).map(|c| prompt_of(&[&system, &stream(10 + c, 70 + 30 * c as usize)])).collect();
    // Without drafts, and with them. The first conversation has drafts from its third turn on. By then the second has
    // read the system prompt with drafts, and left a checkpoint in it.
    let mut resumes_at = [[0u64, 128], [0, 0], [0, 0]];
    for turn in 0..4 {
        let life = Life::start(0, 3, Some(dir.path()));
        let request = |c: usize| MODES[(turn + c) % MODES.len()].request(&prompts[c], 40 + 13 * c as u32);
        let drafts = [0, 1, 2].map(|c| (request(c).k > Some(0)) as usize);
        // The engine cannot start the first before the pool is free again, and by then the others are in
        // the queue. One that came later would resume from the system prompt the first has computed.
        let running: Vec<_> = {
            let _pool = life.ssd.as_ref().unwrap().inner.lock().unwrap();
            (0..3).map(|c| life.engine.submit(request(c)).unwrap()).collect()
        };
        let replies: Vec<_> = running.into_iter().map(|r| Reply::of(&r.collect_blocking())).collect();
        for (c, got) in replies.iter().enumerate() {
            got.assert_same_as(&never_stopped.run(&request(c)), &format!("conversation {c}, turn {turn}"));
            assert_eq!(got.cached, resumes_at[c][drafts[c]], "conversation {c}, turn {turn}");
        }
        for (c, got) in replies.iter().enumerate() {
            let context = (prompts[c].len() + got.tokens.len() - 1) as u64;
            resumes_at[c][..=drafts[c]].fill(floor64(context).max(prompts[c].len() as u64 - 1));
            prompts[c].extend(got.tokens.iter().copied().chain(stream(100 + 10 * turn as u32 + c as u32, 25)));
        }
        assert_eq!(life.stats().restores, replies.iter().filter(|got| got.cached > 0).count() as u64);
        life.shut_down();
    }
}

/// An engine that is stopped before it has written everything loses what it had not written, and
/// nothing else: whatever is there, the next one resumes from it and generates the same.
#[test]
fn an_engine_stopped_in_the_middle_of_a_spill_loses_only_what_it_had_not_written() {
    let never_stopped = Life::start(0, 1, None);
    let first = Mode::Greedy.request(&prompt_of(&[&stream(1, 299)]), 60);
    let answer = never_stopped.run(&first);
    let next = Mode::Greedy.request(&[&first.prompt[..], &answer.tokens, &stream(2, 20)].concat(), 30);
    let want = never_stopped.run(&next);

    let mut resumed_at = vec![];
    for units in 0.. {
        let dir = tempfile::tempdir().unwrap();
        let life = Life::start_by_hand(dir.path());
        life.run(&first);
        let finished = !(0..units).all(|_| life.idle_once());
        life.stop();
        let got = Life::start(0, 1, Some(dir.path())).run(&next);
        got.assert_same_as(&want, &format!("stopped after {units} units"));
        resumed_at.push(got.cached);
        if finished {
            break;
        }
    }
    assert!(resumed_at.is_sorted(), "{resumed_at:?}");
    resumed_at.dedup();
    // The end of the prompt, on the grid and before its last token, then the end of the answer: one
    // transaction each.
    assert_eq!(resumed_at, [0, 256, 299, 320]);
}

/// The state of a model is found by that model only. Here is another one of the same architecture
/// and recipe, whose slots have the same layout to the byte.
#[test]
fn another_model_on_the_same_directory_starts_cold() {
    let dir = tempfile::tempdir().unwrap();
    let request = Mode::Greedy.request(&prompt_of(&[&stream(1, 299)]), 40);
    let mut replies = vec![];
    for (seed, cached) in [(0, 0), (1, 0), (0, 299), (1, 299)] {
        let life = Life::start(seed, 1, Some(dir.path()));
        let got = life.run(&request);
        assert_eq!(got.cached, cached, "model {seed}");
        got.assert_same_as(&Life::start(seed, 1, None).run(&request), &format!("model {seed}"));
        life.shut_down();
        replies.push(got);
    }
    assert_ne!(replies[0].logprobs, replies[1].logprobs, "the test needs two models that differ");
}

/// G-K3 with `--prefill-fp8`: a restart changes nothing within one setting of the switch. The same prompt resumes from
/// rows that the tensor cores have computed, and a continuation from those of the steps behind them; neither is computed
/// again, in whichever arithmetic.
#[test]
fn an_engine_with_prefill_fp8_goes_on_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let start = |dir| Life::start_fp8(PrefillFp8::all(), dir);
    let never_stopped = start(None);
    let prompt = prompt_of(&[&stream(1, 99)]);
    let first = Mode::Greedy.request(&prompt, 40);
    let life = start(Some(dir.path()));
    let answer = life.run(&first);
    answer.assert_same_as(&never_stopped.run(&first), "the first turn");
    life.shut_down();

    let next = Mode::Greedy.request(&[&prompt[..], &answer.tokens, &stream(2, 20)].concat(), 10);
    for (request, cached, what) in [(&first, 99, "the same prompt"), (&next, 128, "a continuation")] {
        let life = start(Some(dir.path()));
        let got = life.run(request);
        got.assert_same_as(&never_stopped.run(request), what);
        assert_eq!(got.cached, cached, "{what}");
        assert_eq!(life.stats().restores, 1, "{what}");
        life.stop();
    }
}

/// What one setting of `--prefill-fp8` has saved, no other one finds (ADR-008, "Names"): the engine starts cold and
/// answers as one that has no SSD prefix cache. A setting that comes back finds its own.
#[test]
fn state_saved_under_another_setting_of_prefill_fp8_is_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let request = Mode::Greedy.request(&prompt_of(&[&stream(1, 99)]), 8);
    let (none, all, some) = (PrefillFp8::NONE, PrefillFp8::all(), PrefillFp8::of(&[Fp8Class::MlpW1, Fp8Class::MlpW2]));
    let mut replies = vec![];
    for (classes, cached) in [(none, 0), (all, 0), (some, 0), (none, 99), (all, 99), (some, 99)] {
        let life = Life::start_fp8(classes, Some(dir.path()));
        let got = life.run(&request);
        assert_eq!(got.cached, cached, "{classes}");
        got.assert_same_as(&Life::start_fp8(classes, None).run(&request), &classes.to_string());
        life.shut_down();
        replies.push(got.logprobs);
    }
    assert!(replies[0] != replies[1] && replies[1] != replies[2] && replies[2] != replies[0], "the settings compute the same");
}

/// Turn `turn` of conversation `id`: the prompt continues the one before and its answer.
fn next_turn(life: &Life, id: u32, turn: u32, conversation: &mut Vec<TokenId>) -> Reply {
    if turn == 0 {
        *conversation = prompt_of(&[&stream(id, 150)]);
    } else {
        conversation.extend(stream(id + turn, 23));
    }
    let got = life.run(&Mode::Greedy.request(conversation, 41));
    conversation.extend(&got.tokens);
    got
}

/// What the engine reports as saved survives `SIGKILL`, at whatever moment it
/// comes: no destructor runs, the writer thread stops in the middle of a transaction, and the lock
/// on the directory goes with the process.
#[test]
fn a_killed_engine_has_kept_everything_it_had_reported_as_saved() {
    const DIR: &str = "SPARKPLUG_SSD_KILLED_IN";
    const ID: &str = "SPARKPLUG_SSD_CONVERSATION";
    const TURNS: u32 = 10;
    if let Some(dir) = std::env::var_os(DIR) {
        // This is the engine that will be killed. If nobody does, it stops after its last turn.
        let life = Life::start(0, 2, Some(Path::new(&dir)));
        let id = std::env::var(ID).unwrap().parse().unwrap();
        let mut conversation = vec![];
        for turn in 0..TURNS {
            next_turn(&life, id, turn, &mut conversation);
            life.idle();
            println!("\nsaved {turn}");
        }
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let never_stopped = Life::start(0, 2, None);
    for (round, (turns, delay)) in [(1, 0), (2, 7), (1, 19), (3, 31), (1, 53)].into_iter().enumerate() {
        let id = 1_000 * (round as u32 + 1);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_killed_engine_has_kept_everything_it_had_reported_as_saved", "--nocapture"])
            .env(DIR, dir.path())
            .env(ID, id.to_string())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok);
        assert!(lines.by_ref().any(|l| l == format!("saved {}", turns - 1)), "round {round}: the engine did not come that far");
        std::thread::sleep(Duration::from_millis(delay));
        child.kill().unwrap();
        child.wait().unwrap();
        // It may have come further in the meantime.
        let saved = lines.filter_map(|l| l.strip_prefix("saved ")?.parse::<u32>().ok()).last().map_or(turns, |t| t + 1);

        let mut conversation = vec![];
        for turn in 0..saved {
            next_turn(&never_stopped, id, turn, &mut conversation);
        }
        let context = conversation.len() as u64 - 1;
        let got = next_turn(&Life::start(0, 2, Some(dir.path())), id, saved, &mut conversation.clone());
        got.assert_same_as(&next_turn(&never_stopped, id, saved, &mut conversation), &format!("round {round}, after {saved} turns"));
        assert!(got.cached >= floor64(context), "round {round}: {saved} turns were saved, {context} tokens, and {} are there", got.cached);
    }
}

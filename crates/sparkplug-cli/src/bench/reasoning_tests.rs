//! The clients of `bench --url` against a model that reasons before it answers. Its answers are scripted; what stands
//! between them and the client is the server `sparkplug serve` runs, with its parser and its streams.
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use clap::Parser;
use sparkplug_core::backend::Backend;
use sparkplug_core::engine::{
    Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, HeadConfig, Predicted, RouterConfig, Timings, Usage,
};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::testing::scripted_generation;
use sparkplug_core::{CachePolicy, HostStatePool, ModelArch, PoolConfig, Rejected, Tokenizer};
use sparkplug_format::{fixture, MemStore, Tekken};
use sparkplug_server::{AppState, ServerConfig, TokenSource};

use super::report::Section;
use super::room::Room;
use super::{decode, soak, Rng};
use crate::cli::{BenchArgs, Cli, Command};

/// Where one answer in a few is not the one the same request got before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plant {
    FirstToken,
    Reasoning,
    /// The reasoning ends a token early, or late: every token is the same one, in the other part.
    SeparatorEarly,
    SeparatorLate,
    Content,
    /// Nothing is wrong but that it stops half-way, and says `length`.
    Short,
}

/// A model whose answer is a function of the prompt and the seed: `[THINK]`, reasoning, `[/THINK]`, content, the end.
/// Now and then a character takes several tokens, so an answer can be cut in the middle of one.
struct Reasoner {
    think: [TokenId; 2],
    eos: TokenId,
    plant: Option<Plant>,
    /// How often each answer of 24 tokens was given.
    given: Mutex<HashMap<u64, u32>>,
    submitted: AtomicU64,
    planted: AtomicU64,
    /// Where the answers for up to 12 tokens ended, which are the beginnings of those for up to 24.
    cuts: Mutex<BTreeMap<&'static str, u64>>,
}

/// The fixture's vocabulary: its 16 specials, the 256 bytes, then pieces of English words.
const BYTES: TokenId = fixture::N_SPECIAL as TokenId;
const PIECES: TokenId = BYTES + 256;

impl Reasoner {
    /// The whole answer, and the place of its `[/THINK]`.
    fn answer(&self, key: u64) -> (Vec<TokenId>, usize) {
        let mut rng = Rng::new(key);
        let mut ids = vec![self.think[0]];
        let mut write = |ids: &mut Vec<TokenId>, n: u64| {
            for _ in 0..n {
                match rng.below(5) {
                    0 => ids.extend(["é", "€", "😀"][rng.below(3) as usize].bytes().map(|b| BYTES + TokenId::from(b))),
                    _ => ids.push(PIECES + rng.below(fixture::VOCAB as u64 - PIECES as u64) as TokenId),
                }
            }
        };
        // Some are over within 12 tokens, and some still reason after 24.
        let reasoning = 1 + key / 3 % if key % 3 == 0 { 3 } else { 31 };
        let content = if key / 93 % 2 == 0 { 2 } else { 3 + key / 186 % 29 };
        write(&mut ids, reasoning);
        let separator = ids.len();
        ids.push(self.think[1]);
        write(&mut ids, content);
        ids.push(self.eos);
        (ids, separator)
    }

    fn cut(&self, ids: &[TokenId], separator: usize, limit: usize) {
        // The bytes of a character past the first start with the bits 10.
        let within = |id: &TokenId| (BYTES + 0x80..BYTES + 0xc0).contains(id);
        let place = match limit {
            n if n >= ids.len() => "nowhere",
            n if within(&ids[n]) => "in a character",
            n if n < separator => "in the reasoning",
            n if n <= separator + 1 => "at the separator",
            _ => "in the content",
        };
        *self.cuts.lock().unwrap().entry(place).or_default() += 1;
    }

    /// `ids` with the difference in it, if it is one that shows within `limit` tokens.
    fn with(&self, plant: Plant, ids: &[TokenId], separator: usize, limit: usize) -> Option<Vec<TokenId>> {
        let mut ids = ids.to_vec();
        let end = ids.len().min(limit);
        let other = |id: TokenId| if id == PIECES { PIECES + 1 } else { PIECES };
        let at = match plant {
            Plant::FirstToken => 1,
            Plant::Reasoning => separator / 2 + 1,
            Plant::SeparatorEarly => separator - 1,
            Plant::SeparatorLate => separator,
            Plant::Content => separator + 2,
            Plant::Short => end / 2,
        };
        match plant {
            _ if at >= end || at == 0 => return None,
            Plant::Reasoning if at >= separator || at < 2 => return None,
            Plant::FirstToken | Plant::Reasoning | Plant::Content => ids[at] = other(ids[at]),
            Plant::SeparatorEarly | Plant::SeparatorLate => ids.swap(at, at + 1),
            Plant::Short => ids.truncate(at),
        }
        Some(ids)
    }
}

impl TokenSource for Reasoner {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        let n = self.submitted.fetch_add(1, Ordering::SeqCst);
        let sampled = req.sampling.temperature > 0.0;
        let seed = if sampled { req.sampling.seed ^ u64::from(req.sampling.temperature.to_bits()) << 32 } else { 0 };
        let key = req.prompt.iter().fold(seed, |h, id| Rng::new(h ^ u64::from(*id)).next());
        let (mut ids, separator) = self.answer(key);
        let limit = req.max_new_tokens as usize;
        if limit == 12 {
            self.cut(&ids, separator, limit);
        }
        // Only in answers that are held against others from their first token to their last, which one with a stop string
        // is not: the sampled ones and those in one piece. And only once the client knows the answer. What the client asks
        // again without the cache, to look a difference up, is held against nothing.
        if limit == 24 && req.cache != CachePolicy::Bypass {
            let mut given = self.given.lock().unwrap();
            let given = given.entry(key).or_default();
            *given += 1;
            if let Some(plant) = self.plant.filter(|_| (sampled || !req.stream) && *given > 5 && n % 3 == 0) {
                if let Some(other) = self.with(plant, &ids, separator, limit) {
                    self.planted.fetch_add(1, Ordering::SeqCst);
                    ids = other;
                }
            }
        }
        if req.ignore_eos {
            ids.pop();
            ids.resize(limit.max(ids.len()), PIECES);
        }
        // A few tokens in an event, as drafts make them, and never the same few.
        let (generation, feed) = scripted_generation(n, 4096);
        let send = |e: Event| feed.events.try_send(e).expect("the answer fits the channel");
        let prompt_tokens = req.prompt.len() as u32;
        send(Event::Started { prompt_tokens, cached_tokens: 0, queue_wait: Duration::ZERO });
        ids.truncate(limit);
        let (mut rest, mut steps) = (&ids[..], Rng::new(n));
        while !rest.is_empty() {
            let (step, more) = rest.split_at(rest.len().min(1 + steps.below(3) as usize));
            send(Event::Tokens { ids: step.iter().copied().collect(), logprobs: None });
            rest = more;
        }
        let reason = if ids.last() == Some(&self.eos) { FinishReason::Stop } else { FinishReason::Length };
        let predicted = Predicted::default();
        let usage = Usage {
            prompt_tokens,
            completion_tokens: ids.len() as u32,
            cached_tokens: 0,
            accepted_prediction_tokens: predicted.accepted,
            rejected_prediction_tokens: predicted.rejected,
        };
        send(Event::Finished { reason, usage, timings: Timings::default() });
        // The clients of a soak open a connection for every request, and there are not so many ports.
        std::thread::sleep(Duration::from_millis(1));
        Ok(generation)
    }
}

/// The server, until the process ends.
fn serve(plant: Option<Plant>) -> (String, Arc<Reasoner>) {
    let dir = tempfile::tempdir().unwrap();
    let (_, made) = fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
    let store = Arc::new(MemStore::from_bytes(&std::fs::read(made.output).unwrap()).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut reference = ReferenceBackend::new();
    let pool = PoolConfig { slots: 1, capacity_tokens: 4096, checkpoint_budget: 1 << 20, turn_keep: 4 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut reference).unwrap();
    let backend: Box<dyn Backend> = Box::new(reference);
    let cfg = EngineConfig {
        max_context: 4096,
        max_concurrency: 1,
        default_k: 0,
        head: HeadConfig { screen: false, ..HeadConfig::default() },
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }).unwrap());
    let source = Arc::new(Reasoner {
        think: ["[THINK]", "[/THINK]"].map(|mark| tokenizer.special(mark).unwrap()),
        eos: engine.info().eos,
        plant,
        given: Mutex::default(),
        submitted: AtomicU64::new(0),
        planted: AtomicU64::new(0),
        cuts: Mutex::default(),
    });
    let cfg = ServerConfig { served_model_names: vec!["reasoner".into()], ..ServerConfig::default() };
    let state = AppState::with_source(engine, source.clone(), Arc::new(tokenizer), cfg);
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || runtime.block_on(sparkplug_server::serve(listener, state, std::future::pending())));
    (url, source)
}

fn args(url: &str, extra: &[&str]) -> BenchArgs {
    let argv = ["sparkplug", "bench", "--url", url];
    match Cli::parse_from(argv.iter().chain(extra)).command {
        Command::Bench(a) => a,
        _ => unreachable!(),
    }
}

fn soak_of(url: &str) -> Section {
    soak::run(&args(url, &["--suite", "soak", "--duration", "1", "--max-concurrency", "4"]), &mut Room::new()).expect("the soak runs")
}

fn count(s: &Section, key: &str) -> u64 {
    s.body[key].as_u64().unwrap_or_else(|| panic!("{key} in {:?}", s.body.keys().collect::<Vec<_>>()))
}

/// The first turn of a conversation asks for 12 tokens of an answer that others ask 24 of. Cut within the reasoning, the
/// short one has no content where the long one has some, and that is no difference.
#[test]
#[allow(clippy::print_stdout)] // the counts, with --nocapture
fn a_model_that_reasons_is_not_taken_for_one_that_changes_its_answers() {
    let (url, model) = serve(None);
    let (mut compared, mut rounds) = (0, 0);
    while compared < 2000 {
        let s = soak_of(&url);
        assert_eq!((count(&s, "errors"), count(&s, "invariant_violations"), count(&s, "answers_differing")), (0, 0, 0), "{:#?}", s.notes);
        for kind in ["short", "long", "sampled", "turn", "stop", "cancel", "tools", "plain"] {
            assert!(!s.body["scenarios"][kind].is_null(), "scenario {kind}: {}", s.body["scenarios"]);
        }
        assert!(s.notes.iter().any(|n| n.starts_with("the stop scenario had nothing to stop in ")), "{:#?}", s.notes);
        (compared, rounds) = (compared + count(&s, "answers_compared"), rounds + 1);
        assert!(rounds < 60, "{compared} answers compared in {rounds} soaks of a second");
    }
    // It is only worth something if the short answers ended in all of these places.
    let cuts = model.cuts.lock().unwrap();
    for place in ["nowhere", "in the reasoning", "at the separator", "in the content", "in a character"] {
        assert!(cuts.contains_key(place), "no answer of 12 tokens was cut {place}: {cuts:?}");
    }
    println!("{compared} answers compared in {rounds} soaks, none of them differs; answers of 12 tokens were cut {cuts:?}");
}

#[test]
#[allow(clippy::print_stdout)] // the counts, with --nocapture
fn a_model_that_reasons_and_does_change_its_answers_is_found_out_every_time() {
    for plant in [Plant::FirstToken, Plant::Reasoning, Plant::SeparatorEarly, Plant::SeparatorLate, Plant::Content, Plant::Short] {
        let (url, model) = serve(Some(plant));
        let s = soak_of(&url);
        let planted = model.planted.load(Ordering::SeqCst);
        println!("{plant:?}: {planted} planted, {} found in {} answers compared", count(&s, "answers_differing"), count(&s, "answers_compared"));
        assert!(planted > 0, "{plant:?}: none planted");
        assert_eq!((count(&s, "answers_differing"), count(&s, "errors")), (planted, 0), "{plant:?}: {:#?}", s.notes);
        // An answer that says `length` before it has that many tokens breaks a rule of its own.
        let broken = if plant == Plant::Short { 2 * planted } else { planted };
        assert_eq!(count(&s, "invariant_violations"), broken, "{plant:?}: {:#?}", s.notes);
        assert_eq!(s.gates[0].verdict(), super::report::Verdict::Fail, "{}", s.gates[0].line());
    }
}

/// In process a pass has `--max-tokens` tokens, whatever the model has to say. Over HTTP it ended where the answer did.
#[test]
fn a_decode_pass_over_http_is_as_long_as_one_in_process() {
    let (url, _) = serve(None);
    let s = decode::run(&args(&url, &["--suite", "decode", "--passes", "2", "--max-tokens", "1000"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    let passes = s.body["passes"].as_array().unwrap();
    assert!(!passes.is_empty() && passes.iter().all(|p| p["completion_tokens"] == 1000), "{passes:?}");
    assert!(!s.notes.iter().any(|n| n.contains("the server stopped early")), "{:?}", s.notes);
}

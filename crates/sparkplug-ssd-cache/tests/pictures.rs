//! The identity of a picture in the prefix cache (docs/P6_VISION_GPU.md §6.3): two prompts that differ in a picture
//! only have the same tokens, and every tier has to tell them apart. Each answer is held against that of an engine
//! that has served nothing else, by its tokens and by the bits of its log-probabilities.
#![cfg(unix)]

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use sparkplug_core::arch::PrefillFp8;
use sparkplug_core::engine::{Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, RouterConfig};
use sparkplug_core::ids::TokenId;
use sparkplug_core::numerics::bf16_slice_to_f32;
use sparkplug_core::picture::{run_tokens, Picture, PictureInput};
use sparkplug_core::reference::vision::VisionEncoderWeights;
use sparkplug_core::testing::{SharedBackend, SharedPool};
use sparkplug_core::weights::{WeightStore, LAYER_GLOBAL};
use sparkplug_core::{Backend, HostStatePool, ModelArch, PoolConfig, SamplingParams, StatePool};
use sparkplug_format::convert::vision::roles;
use sparkplug_format::fixture::vision::{build_artifact, config, BREAK, END, IMG};
use sparkplug_format::MemStore;
use sparkplug_models::arch_from_store;
use sparkplug_ssd_cache::pool::{namespace, this_build};
use sparkplug_ssd_cache::{SsdCacheConfig, SsdStatePool};

fn artifact() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, report) = build_artifact(dir.path(), 7, true).unwrap();
        std::fs::read(&report.output).unwrap()
    })
}

/// The tiers behind the slots.
#[derive(Clone, Copy, Default)]
struct Tiers<'a> {
    slots: u32,
    /// Bytes of the RAM tier.
    ram: u64,
    ssd: Option<&'a Path>,
}

struct Life {
    engine: Engine,
    ssd: Option<SharedPool<SsdStatePool<HostStatePool>>>,
}

impl Life {
    fn start(tiers: Tiers<'_>) -> Life {
        let weights = Arc::new(MemStore::from_bytes(artifact()).unwrap());
        let mut reference = sparkplug_core::reference::ReferenceBackend::new();
        let tensors = roles(&config()).into_iter().map(|(role, layer)| {
            let layer = (layer != LAYER_GLOBAL).then_some(layer);
            bf16_slice_to_f32(weights.tensor(role, layer).unwrap().host)
        });
        let encoder = VisionEncoderWeights::of(&config(), tensors.collect()).unwrap();
        reference.open_pictures(config(), encoder, 256).unwrap();
        let mut backend = SharedBackend(Arc::new(std::sync::Mutex::new(reference)));

        let router = RouterConfig::default();
        let arch = arch_from_store(weights.as_ref(), &router).unwrap();
        let geometry = arch.state_geometry();
        let cfg = EngineConfig { max_context: 1024, queue_capacity: 8, default_k: 0, ..Default::default() };
        let pool = PoolConfig { slots: tiers.slots, capacity_tokens: 1024, checkpoint_budget: 64 << 20, turn_keep: 8 };
        let ram = HostStatePool::new(geometry, pool, &mut backend).unwrap();
        let ram = if tiers.ram > 0 { ram.with_ram_tier(tiers.ram, &mut backend).unwrap() } else { ram };
        let (pool, ssd): (Box<dyn StatePool>, _) = match tiers.ssd {
            None => (Box::new(ram), None),
            Some(dir) => {
                let a = weights.artifact();
                static BUILD: OnceLock<String> = OnceLock::new();
                let build = BUILD.get_or_init(|| this_build().unwrap());
                let ns = namespace(a.header.uuid, a.arch(), a.recipe(), &geometry, backend.caps(), build, &router, PrefillFp8::NONE).unwrap();
                let cfg = SsdCacheConfig { idle_delay: Duration::ZERO, segment_bytes: 16 << 20, chunk_bytes: 1 << 20, min_free_bytes: 0, ..Default::default() };
                let (pool, report) = SsdStatePool::open(ram, dir, &ns, cfg).unwrap();
                assert!(report.is_some());
                let pool = SharedPool::new(pool);
                (Box::new(pool.clone()), Some(pool))
            }
        };
        Life { engine: Engine::open(cfg, EngineParts { arch, weights, backend: Box::new(backend), pool }).unwrap(), ssd }
    }

    fn run(&self, request: &GenerateRequest) -> Reply {
        let mut reply = Reply::default();
        for event in self.engine.submit(request.clone()).unwrap().collect_blocking() {
            match event {
                Event::Started { cached_tokens, .. } => reply.cached = cached_tokens as usize,
                Event::Tokens { ids, logprobs } => {
                    reply.tokens.extend_from_slice(&ids);
                    let bits =
                        |l: &sparkplug_core::engine::TokenLogprobs| [(l.token, l.logprob)].iter().chain(&l.top).map(|&(t, p)| (t, p.to_bits())).collect();
                    reply.logprobs.extend(logprobs.iter().flatten().map(bits));
                }
                Event::Finished { reason, .. } => assert_eq!(reason, FinishReason::Length),
                Event::Failed(error) => panic!("{error}"),
            }
        }
        reply
    }

    fn restores(&self) -> u64 {
        self.ssd.as_ref().unwrap().inner.lock().unwrap().monitor().unwrap().stats().unwrap().restores
    }

    /// Stops once everything is on the drive.
    fn shut_down(self) {
        let started = Instant::now();
        let unsaved = || self.ssd.as_ref().unwrap().inner.lock().unwrap().monitor().unwrap().stats().unwrap().unsaved_slots;
        while unsaved() > 0 {
            assert!(started.elapsed() < Duration::from_secs(60), "idle work without end");
            std::thread::sleep(Duration::from_millis(1));
        }
        self.engine.shutdown(Duration::from_secs(60)).unwrap();
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
struct Reply {
    cached: usize,
    tokens: Vec<TokenId>,
    logprobs: Vec<Vec<(TokenId, u32)>>,
}

/// What a prompt is made of.
#[derive(Clone)]
enum Part {
    Text(Vec<TokenId>),
    Pic(Arc<PictureInput>),
}
use Part::{Pic, Text};

/// Picture `id` of `rows` by `columns` tokens.
fn picture(id: u32, rows: u32, columns: u32) -> Arc<PictureInput> {
    let value = |i: u32| ((i * 37 + id * 101 + (i * i) % 113 * (id + 3)) % 255) as f32 / 127.5 - 1.0;
    Arc::new(PictureInput::new((0..3 * 64 * rows * columns).map(value).collect(), columns * 8, rows * 8).unwrap())
}

/// `n` tokens of text number `id`; none is special in the fixture.
fn text(id: u32, n: usize) -> Part {
    Text((0..n as u32).map(|i| 18 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 494).collect())
}

/// The tokens of a prompt, and its pictures.
fn prompt(parts: &[Part]) -> (Vec<TokenId>, Vec<Picture>) {
    let (mut ids, mut pictures) = (vec![1], vec![]);
    for part in parts {
        match part {
            Text(t) => ids.extend(t),
            Pic(image) => {
                pictures.push(Picture { at: ids.len(), image: image.clone() });
                let (rows, columns) = (image.height() / 8, image.width() / 8);
                for r in 0..rows {
                    ids.extend((0..columns).map(|_| IMG));
                    ids.push(if r + 1 == rows { END } else { BREAK });
                }
            }
        }
    }
    (ids, pictures)
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Greedy,
    Sampled,
    /// Two drafts a step, verified by the host sampler; the prompt pass writes the drafter's rows too.
    Drafted,
    DraftedInGraph,
}
const MODES: [Mode; 4] = [Mode::Greedy, Mode::Sampled, Mode::Drafted, Mode::DraftedInGraph];

impl Mode {
    fn ask(self, parts: &[Part]) -> GenerateRequest {
        let sampling = match self {
            Mode::Sampled => SamplingParams { temperature: 0.8, top_p: 0.9, seed: 7, ..SamplingParams::greedy() },
            _ => SamplingParams::greedy(),
        };
        let k = if matches!(self, Mode::Drafted | Mode::DraftedInGraph) { 2 } else { 0 };
        let logprobs = (!matches!(self, Mode::DraftedInGraph)).then_some(5);
        let (ids, pictures) = prompt(parts);
        GenerateRequest { pictures, sampling, k: Some(k), logprobs, ignore_eos: true, ..GenerateRequest::greedy(ids, 24) }
    }
}

/// The answer of an engine that has served nothing else.
fn fresh(request: &GenerateRequest) -> Reply {
    Life::start(Tiers { slots: 1, ..Default::default() }).run(request)
}

/// Asks, and holds the answer against that of a fresh engine. Returns the tokens that came out of the cache.
#[track_caller]
fn same_as_fresh(life: &Life, request: &GenerateRequest, what: &str) -> usize {
    let (got, want) = (life.run(request), fresh(request));
    assert_eq!(want.cached, 0);
    assert_eq!(got.tokens, want.tokens, "{what}: other tokens, resumed at {}", got.cached);
    assert_eq!(got.logprobs, want.logprobs, "{what}: other log-probabilities, resumed at {}", got.cached);
    got.cached
}

/// Text, a picture, text. The pictures of one size have the same tokens everywhere.
fn around(image: &Arc<PictureInput>) -> [Part; 3] {
    [text(1, 90), Pic(image.clone()), text(2, 40)]
}
/// Where the picture of [`around`] begins and ends.
const BEGINS: usize = 91;
const ENDS: usize = BEGINS + 6 * 9;

/// The answers the gate compares are of a model that sees the difference: without this the gate would say nothing.
#[test]
fn the_answers_depend_on_the_picture() {
    assert_eq!(run_tokens((6, 8)), ENDS - BEGINS);
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    for mode in [Mode::Greedy, Mode::Drafted] {
        let [a, b] = [&a, &b].map(|p| mode.ask(&around(p)));
        assert_eq!(a.prompt, b.prompt);
        let blank = GenerateRequest { pictures: vec![], ..a.clone() };
        let answers = [&a, &b, &blank].map(|r| fresh(r).logprobs);
        assert!(answers[0] != answers[1] && answers[0] != answers[2] && answers[1] != answers[2], "{mode:?}");
        assert_eq!(answers[0], fresh(&a).logprobs, "{mode:?}: and on nothing else");
    }
}

/// One slot: the second prompt finds the first one's state in it, which is the same up to the picture.
#[test]
fn the_slot_of_one_picture_does_not_serve_another() {
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    for mode in MODES {
        let life = Life::start(Tiers { slots: 1, ..Default::default() });
        let ask = |p| mode.ask(&around(p));
        assert_eq!(same_as_fresh(&life, &ask(&a), &format!("{mode:?}, A")), 0);
        let cached = same_as_fresh(&life, &ask(&b), &format!("{mode:?}, B behind A"));
        assert!(cached <= BEGINS, "{mode:?}: B resumed at {cached}, inside of its picture");
        // The picture that was there last serves itself, up to the end of its prompt.
        let cached = same_as_fresh(&life, &ask(&b), &format!("{mode:?}, B again"));
        assert!(cached > ENDS, "{mode:?}: B again resumed at {cached} only");
        // The same tokens without a picture, and then with one again.
        let blank = GenerateRequest { pictures: vec![], ..ask(&a) };
        let cached = same_as_fresh(&life, &blank, &format!("{mode:?}, no picture"));
        assert!(cached <= BEGINS, "{mode:?}: the tokens alone resumed at {cached}, inside of the picture");
        let cached = same_as_fresh(&life, &ask(&a), &format!("{mode:?}, A behind no picture"));
        assert!(cached <= BEGINS, "{mode:?}: A resumed at {cached}, inside of its picture");
    }
}

/// Several pictures: which one stands where is a part of the prefix, and so is every one of them.
#[test]
fn the_order_of_pictures_and_each_of_them_count() {
    let (a, b, c) = (picture(1, 4, 5), picture(2, 4, 5), picture(3, 2, 3));
    let both = |x: &Arc<PictureInput>, y: &Arc<PictureInput>| {
        Mode::Greedy.ask(&[text(1, 70), Pic(x.clone()), text(2, 9), Pic(y.clone()), Pic(c.clone()), text(3, 30)])
    };
    let (first, second) = (71, 71 + 24 + 9);
    let life = Life::start(Tiers { slots: 1, ..Default::default() });
    for (request, most, what) in
        [(both(&a, &b), 0, "A B"), (both(&a, &a), second, "A A"), (both(&b, &a), first, "B A"), (both(&b, &b), second, "B B"), (both(&a, &b), first, "A B")]
    {
        let cached = same_as_fresh(&life, &request, what);
        assert!(cached <= most, "{what} resumed at {cached}, and only {most} are the same");
    }
}

/// Two slots and the checkpoints of the tree: each conversation goes on from its own picture.
#[test]
fn two_conversations_go_on_each_from_its_own_picture() {
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    for mode in MODES {
        let life = Life::start(Tiers { slots: 2, ..Default::default() });
        let longer = |p, n: u32| mode.ask(&[&around(p)[..], &[text(3 + n, 60)]].concat());
        for p in [&a, &b] {
            same_as_fresh(&life, &mode.ask(&around(p)), &format!("{mode:?}, the first turn"));
        }
        for (turn, p) in [&a, &b, &b, &a, &a, &b].into_iter().enumerate() {
            let cached = same_as_fresh(&life, &longer(p, turn as u32 % 3), &format!("{mode:?}, turn {turn}"));
            assert!(cached >= ENDS, "{mode:?}, turn {turn}: resumed at {cached}, in front of the end of the picture");
        }
    }
}

/// All at once, in as many slots and in fewer: the second waits for the text they share, never for the picture.
#[test]
fn prompts_with_different_pictures_at_the_same_time() {
    let pictures = [picture(1, 6, 8), picture(2, 6, 8), picture(1, 6, 8), picture(3, 6, 8)];
    for slots in [2, 4] {
        for mode in [Mode::Greedy, Mode::Drafted] {
            let requests: Vec<_> = pictures.iter().map(|p| mode.ask(&[&[text(9, 230)], &around(p)[..]].concat())).collect();
            let want: Vec<_> = requests.iter().map(fresh).collect();
            let life = Life::start(Tiers { slots, ..Default::default() });
            let running: Vec<_> = requests.iter().map(|r| life.engine.submit(r.clone()).unwrap()).collect();
            for (n, (r, want)) in running.into_iter().zip(&want).enumerate() {
                let tokens: Vec<_> = r.collect_blocking().iter().flat_map(|e| if let Event::Tokens { ids, .. } = e { ids.to_vec() } else { vec![] }).collect();
                assert_eq!(tokens, want.tokens, "{mode:?}, request {n} of {slots} slots");
            }
        }
    }
}

/// What a slot had is in host memory once others have taken it.
#[test]
fn the_ram_tier_tells_pictures_apart() {
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    for mode in MODES {
        let life = Life::start(Tiers { slots: 1, ram: 256 << 20, ..Default::default() });
        let other = |n: u32| mode.ask(&[text(20 + n, 200)]);
        same_as_fresh(&life, &mode.ask(&around(&a)), &format!("{mode:?}, A"));
        same_as_fresh(&life, &other(0), &format!("{mode:?}, a text"));
        let cached = same_as_fresh(&life, &mode.ask(&around(&b)), &format!("{mode:?}, B with A in the RAM tier"));
        assert!(cached <= BEGINS, "{mode:?}: B resumed at {cached}, inside of its picture");
        same_as_fresh(&life, &other(1), &format!("{mode:?}, another text"));
        for (p, name) in [(&a, "A"), (&b, "B")] {
            let cached = same_as_fresh(&life, &mode.ask(&around(p)), &format!("{mode:?}, {name} out of the RAM tier"));
            assert!(cached >= ENDS, "{mode:?}: {name} resumed at {cached}, in front of the end of its picture");
            same_as_fresh(&life, &other(2), &format!("{mode:?}, a third text"));
        }
    }
}

/// An engine numbers its pictures as they come, so the numbers of one mean others in the next. What is on the drive
/// goes by what the pictures are.
#[test]
fn the_drive_tells_pictures_apart_after_a_restart() {
    let (a, b, c) = (picture(1, 6, 8), picture(2, 6, 8), picture(3, 6, 8));
    for mode in MODES {
        let dir = tempfile::tempdir().unwrap();
        let start = || Life::start(Tiers { slots: 1, ssd: Some(dir.path()), ..Default::default() });
        let first = start();
        same_as_fresh(&first, &mode.ask(&around(&a)), &format!("{mode:?}, A"));
        first.shut_down();

        // B is the first picture of this engine, as A was of the last.
        let second = start();
        let cached = same_as_fresh(&second, &mode.ask(&around(&b)), &format!("{mode:?}, B with A on the drive"));
        assert!(cached <= BEGINS, "{mode:?}: B resumed at {cached}, inside of its picture");
        second.shut_down();

        // Both are there now, and C is the first. One after the other, so that each has to come from the drive.
        let third = start();
        let cached = same_as_fresh(&third, &mode.ask(&around(&c)), &format!("{mode:?}, C with A and B on the drive"));
        assert!(cached <= BEGINS, "{mode:?}: C resumed at {cached}, inside of its picture");
        for (p, name) in [(&b, "B"), (&a, "A")] {
            let before = third.restores();
            let cached = same_as_fresh(&third, &mode.ask(&around(p)), &format!("{mode:?}, {name} from the drive"));
            assert!(cached >= ENDS, "{mode:?}: {name} resumed at {cached}, in front of the end of its picture");
            assert_eq!(third.restores(), before + 1, "{mode:?}: {name} came from somewhere else");
        }
        // And the tokens alone are none of the three.
        let blank = GenerateRequest { pictures: vec![], ..mode.ask(&around(&a)) };
        let cached = same_as_fresh(&third, &blank, &format!("{mode:?}, no picture"));
        assert!(cached <= BEGINS, "{mode:?}: the tokens alone resumed at {cached}, inside of the picture");
    }
}

/// The rows that the encoder has made are kept by picture, in front of every tier. The prompts have nothing in common but
/// their pictures, so all that can be wrong here is whose rows a picture is given: those of another in the same size, of
/// another size with the same values, or its own. And each picture is encoded once.
#[test]
fn the_rows_that_are_kept_are_those_of_the_picture() {
    let a = picture(1, 6, 8);
    let turned = Arc::new(PictureInput::new(a.chw().to_vec(), a.height(), a.width()).unwrap());
    let pictures = [a, picture(2, 6, 8), turned, picture(3, 6, 8)];
    for mode in MODES {
        let life = Life::start(Tiers { slots: 1, ..Default::default() });
        for round in 0..3 {
            for (n, p) in pictures.iter().enumerate() {
                let question = [text(20 + 4 * round + n as u32, 40), Pic(p.clone()), text(50 + 4 * round + n as u32, 25)];
                let cached = same_as_fresh(&life, &mode.ask(&question), &format!("{mode:?}, picture {n}, round {round}"));
                assert!(cached <= 1, "{mode:?}: the prompts have {cached} tokens in common");
            }
        }
        let s = life.engine.stats();
        assert_eq!((s.pictures_encoded, s.picture_cache_misses, s.picture_cache_hits), (4, 4, 8), "{mode:?}");
        let bytes = 4 * 48 * 2 * sparkplug_format::fixture::D as u64;
        assert_eq!(s.picture_cache_bytes, bytes, "{mode:?}");
    }
}

/// A question right behind a picture that is in a slot: the prefix begins again inside the picture, and its last rows come
/// from those that are kept.
#[test]
fn another_question_right_behind_a_picture_does_not_encode_it_again() {
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    for mode in MODES {
        let life = Life::start(Tiers { slots: 2, ..Default::default() });
        for round in 0..3 {
            for (p, name) in [(&a, "A"), (&b, "B")] {
                let question = [text(1, 90), Pic(p.clone()), text(50 + round, 25)];
                let cached = same_as_fresh(&life, &mode.ask(&question), &format!("{mode:?}, {name}, question {round}"));
                assert!(round == 0 || (BEGINS..ENDS).contains(&cached), "{mode:?}: {name} resumed at {cached}, not inside of its picture");
            }
        }
        let s = life.engine.stats();
        assert_eq!((s.pictures_encoded, s.picture_cache_hits), (2, 4), "{mode:?}");
    }
}

/// A request that may not leave or use anything does neither.
#[test]
fn a_request_past_the_cache_leaves_nothing_of_its_picture() {
    use sparkplug_core::CachePolicy;
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    let life = Life::start(Tiers { slots: 1, ..Default::default() });
    let past = |p| GenerateRequest { cache: CachePolicy::Bypass, ..Mode::Greedy.ask(&around(p)) };
    for (request, what) in [(past(&a), "A"), (past(&a), "A again"), (past(&b), "B")] {
        assert_eq!(same_as_fresh(&life, &request, what), 0, "{what}");
    }
    assert_eq!(same_as_fresh(&life, &Mode::Greedy.ask(&around(&a)), "A with the cache"), 0);
}

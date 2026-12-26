//! Whole engines for the tests of this crate, over a model that one can say by heart: behind the token `t` comes
//! `t + 1`. The architectures are in other crates, and with them the tests of what a model computes. Here are
//! those of what the engine answers for whatever the model is.
use super::*;
use crate::arch::{
    ArchSpec, BoundArch, ChatDialect, Limits, PrefillRows, ProgramOutputs, ScratchMap, ScratchPlan, StateGeometry, StepPart, StepShape, TensorReq,
};
use crate::backend::*;
use crate::error::{ArchError, WeightError};
use crate::ids::{Position, TokenId};
use crate::state::{HostStatePool, PoolConfig};
use crate::testing::{DemandBackend, DemandMemory, Gate, GatedEngine, InterposedBackend, OpenOnDrop, SharedBackend};
use crate::weights::{HostRegion, MetaKind, Residency, TensorFormat, TensorRole, TensorView};

mod pages;

/// The tokens, and the elements of an activation: that of the token `t` is 1 at place `t` and 0 elsewhere.
const V: u32 = 64;
/// No answer below gets as far.
const EOS: TokenId = V - 1;
const CONTEXT: u32 = 256;

/// The model's two tables: the embeddings, and the head that finds `t + 1` in the activation of `t`.
struct Tables(Vec<u16>);

impl Tables {
    const BYTES: u64 = V as u64 * V as u64 * 2;

    fn new() -> Tables {
        let one_at = |place: u32| (0..V).map(move |i| if i == place { 0x3f80 } else { 0 });
        Tables((0..V).flat_map(one_at).chain((0..V).flat_map(|t| one_at((t + V - 1) % V))).collect())
    }
}

impl WeightStore for Tables {
    fn arch_id(&self) -> ArchId {
        ArchId::TINY_FIXTURE
    }
    fn recipe(&self) -> RecipeId {
        RecipeId::INT4
    }
    fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
        Err(WeightError::Missing { role: role as u16, layer })
    }
    fn tensors(&self) -> &[TensorDesc] {
        &[]
    }
    fn metadata(&self, _: MetaKind) -> Option<&[u8]> {
        None
    }
    fn residency(&self) -> Residency {
        Residency::HostOnly
    }
    fn total_bytes(&self) -> u64 {
        2 * Tables::BYTES
    }
    fn payload_region(&self) -> HostRegion {
        HostRegion { addr: self.0.as_ptr() as u64, bytes: self.total_bytes() }
    }
}

struct Counting(ArchSpec);

impl Counting {
    /// No drafter of its own, and windows as long as they get for the drafts of the host.
    fn new(max_context: u32) -> Counting {
        let spec = ArchSpec {
            name: "counting",
            vocab_size: V,
            d_model: V,
            n_blocks: 0,
            max_context,
            max_k: 0,
            max_window_k: 7,
            bos: 1,
            eos: EOS,
            dialect: ChatDialect::Raw,
        };
        Counting(spec)
    }
}

impl ModelArch for Counting {
    fn id(&self) -> ArchId {
        ArchId::TINY_FIXTURE
    }
    fn spec(&self) -> &ArchSpec {
        &self.0
    }
    fn required_tensors(&self, _: RecipeId) -> Vec<TensorReq> {
        vec![]
    }
    fn state_geometry(&self) -> StateGeometry {
        StateGeometry { kv_layers: 1, kv_row_bytes: 8, index_key_bytes: 0, recurrent_bytes: 0, checkpoint_grid: 64, ring_entries: 1 }
    }
    fn scratch_plan(&self, l: &Limits) -> ScratchPlan {
        let rows = l.max_prefill_rows.max(l.max_step_entries * l.max_step_rows) as u64;
        ScratchPlan { buffers: vec![("x".into(), rows * V as u64 * 2), ("logits".into(), rows * V as u64 * 4), ("sampled".into(), rows * 4)] }
    }
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, _: RecipeId) -> Result<Box<dyn BoundArch>, ArchError> {
        let square = |dev| SpkWeight { dev, bytes: Tables::BYTES, format: TensorFormat::RawBf16 as u32, n: V, k: V, ..Default::default() };
        let at = weights.payload_region().addr;
        let outputs = ProgramOutputs { logits: scratch.get("logits")?, sampled: scratch.get("sampled")? };
        let (ctl, ids) = (scratch.control.ctl, scratch.control.ids);
        Ok(Box::new(Bound { embed: square(at), head: square(at + Tables::BYTES), x: scratch.get("x")?, ctl, ids, outputs }))
    }
    fn max_step_entries(&self) -> u32 {
        MAX_STEP_BATCH
    }
    /// None of its kernels reaches a KV row.
    fn reads_page_tables(&self) -> bool {
        true
    }
}

struct Bound {
    embed: SpkWeight,
    head: SpkWeight,
    x: Dev,
    ctl: Dev,
    ids: Dev,
    outputs: ProgramOutputs,
}

impl BoundArch for Bound {
    /// The model remembers nothing: its pass over a prompt looks the tokens up and leaves it at that.
    fn emit_prefill(&self, p: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let looked_up = SpkEmbedGatherArgs { ids: self.ids, table: self.embed, plain: self.x, rows: p.len, d_model: V, ..Default::default() };
        Ok(sink.launch(&KernelCall::EmbedGather(&looked_up))?)
    }
    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError> {
        let (ctl, x, ProgramOutputs { logits, sampled }) = (self.ctl, self.x, self.outputs);
        let entry_rows = 1 + shape.k as u32;
        let rows = shape.entries as u32 * entry_rows;
        if shape.part != StepPart::DraftOnly {
            let windows = SpkEmbedGatherArgs { ctl, table: self.embed, plain: x, rows, d_model: V, entry_rows, ..Default::default() };
            sink.launch(&KernelCall::EmbedGather(&windows))?;
            sink.launch(&KernelCall::HeadScreen(&SpkHeadArgs { head: self.head, x, logits, ctl, ops: SPK_HEAD_FULL, rows, entry_rows, ..Default::default() }))?;
        }
        let ops = match shape.part {
            StepPart::Whole => SPK_SV_SAMPLE | SPK_SV_VERIFY,
            StepPart::DraftOnly => SPK_SV_VERIFY,
            StepPart::TargetOnly | StepPart::HeadOnly => return Ok(()),
        };
        let sample = SpkSampleArgs { ctl, logits, sampled, ops, rows, vocab: V, ring_entries: 1, entry_rows, ..Default::default() };
        Ok(sink.launch(&KernelCall::SampleVerify(&sample))?)
    }
    fn outputs(&self) -> ProgramOutputs {
        self.outputs
    }
}

fn config() -> EngineConfig {
    let head = HeadConfig { screen: false, ..Default::default() };
    EngineConfig { max_context: CONTEXT, max_concurrency: 1, max_prefill_rows: 16, head, ..Default::default() }
}

/// An engine on `backend` whose slots have room for `capacity` tokens each.
fn open_on(cfg: EngineConfig, capacity: Position, mut backend: Box<dyn Backend>) -> Result<Engine, EngineError> {
    let arch = Arc::new(Counting::new(CONTEXT));
    let slots = PoolConfig { slots: 2, capacity_tokens: capacity, checkpoint_budget: 0, turn_keep: 0 };
    let pool = Box::new(HostStatePool::new(arch.state_geometry(), slots, backend.as_mut()).unwrap());
    Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend, pool })
}

fn open(cfg: EngineConfig, capacity: Position) -> Result<Engine, EngineError> {
    open_on(cfg, capacity, Box::new(SharedBackend::new()))
}

/// An engine that stops at its gate in front of every launch of `family`, until the test lets it go on.
fn held_at(family: &'static str, max_concurrency: u32) -> (Gate, GatedEngine) {
    let backend = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(move |c| c.family() == family));
    let gate = backend.gate.clone();
    let e = open_on(EngineConfig { max_concurrency, ..config() }, CONTEXT as Position, Box::new(backend)).unwrap();
    (gate.clone(), GatedEngine::new(&gate, e))
}

fn timings(ev: &[Event]) -> Timings {
    match ev.last() {
        Some(Event::Finished { timings, .. }) => *timings,
        other => panic!("the request did not finish: {other:?}"),
    }
}

/// The tokens of each step that emitted any.
fn steps(ev: &[Event]) -> Vec<usize> {
    ev.iter().filter_map(|e| if let Event::Tokens { ids, .. } = e { Some(ids.len()) } else { None }).collect()
}

#[test]
fn the_model_counts_and_the_prompt_may_take_several_passes() {
    let e = open(config(), CONTEXT as Position).unwrap();
    let prompt: Vec<TokenId> = (0..40).map(|i| 50 - i).collect();
    let ev = e.submit(GenerateRequest::greedy(prompt, 12)).unwrap().collect_blocking();
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((12..24).collect(), Some(FinishReason::Length)));
    let st = e.stats();
    assert_eq!((st.prefill_passes, st.kv_on_demand_reserved_bytes, st.kv_on_demand_mapped_bytes), (3, 0, 0), "slots that have their memory");
    // To the end of what it knows, which is its EOS.
    let ev = e.submit(GenerateRequest::greedy(vec![1, 50], 100)).unwrap().collect_blocking();
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((51..V).collect(), Some(FinishReason::Stop)));
}

/// A step control block has room for 16 stop tokens. A request may name more, and any of them ends its answer:
/// drawn on the device or by the host, in a step of its own or in a window whose other tokens are certain.
#[test]
fn an_answer_ends_at_any_of_its_stop_tokens_however_many_there_are() {
    let e = open(config(), CONTEXT as Position).unwrap();
    let stopped_by = |stops: &[TokenId], ignore_eos: bool| {
        let plain = GenerateRequest { stop_token_ids: stops.into(), ignore_eos, ..GenerateRequest::greedy(vec![1], 30) };
        let logprobs = GenerateRequest { logprobs: Some(1), ..plain.clone() };
        let certain =
            |r: &GenerateRequest| GenerateRequest { constraint: Some(Box::new(Dictation::of(&(2..32).collect::<Vec<_>>()))), dictated: 30, ..r.clone() };
        for r in [certain(&plain), certain(&logprobs), plain, logprobs] {
            let at = format!("{} stop tokens, {r:?}", stops.len());
            let ev = e.submit(r).unwrap().collect_blocking();
            assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((2..=9).collect(), Some(FinishReason::Stop)), "{at}");
        }
    };
    // The answer meets 9 and none of the others.
    let others: Vec<TokenId> = (20..60).collect();
    for n in [0, 14, 15, 16, 17, 40] {
        for ignore_eos in [false, true] {
            stopped_by(&[&others[..n], &[9]].concat(), ignore_eos);
        }
    }
    // One that is named again takes no room, nor does the EOS.
    stopped_by(&[&[20; 30][..], &[EOS; 3], &[9]].concat(), false);
}

/// A matched stop is an accepted draft. It ends the window before the bonus or any further matches.
#[test]
fn stops_only_credit_emitted_drafts() {
    for k in [0u8, 2, 7] {
        let words: Vec<_> = (2..4 + k as u32).collect(); // first token, k drafts and a bonus
        for stop in words.iter().copied().map(Some).chain([None]) {
            let e = open(config(), CONTEXT as Position).unwrap();
            let count = stop.map_or(words.len(), |t| t as usize - 1);
            let accepted = (count - 1).min(k as usize);
            for (i, logprobs) in [None, Some(1)].into_iter().enumerate() {
                let request = GenerateRequest {
                    k: Some(k),
                    constraint: Some(Box::new(Dictation::of(&words))),
                    dictated: words.len() as u32,
                    stop_token_ids: stop.into_iter().collect(),
                    logprobs,
                    ..GenerateRequest::greedy(vec![1], words.len() as u32)
                };
                let ev = e.submit(request).unwrap().collect_blocking();
                assert_eq!(emitted_tokens(&ev), words[..count]);
                assert_eq!(finish_reason(&ev), Some(if stop.is_some() { FinishReason::Stop } else { FinishReason::Length }));
                assert_eq!(steps(&ev), if count == 1 { vec![1] } else { vec![1, count - 1] });
                assert_eq!(timings(&ev).steps, u32::from(count > 1));
                assert_eq!(timings(&ev).mean_a, (count - 1) as f64);
                assert_eq!(e.telemetry().mean_accepted_tokens(), (count - 1) as f64);
                assert_eq!(e.stats().forced_accepted, ((i + 1) * accepted) as u64);
            }
            if count > 1 {
                let by = e.telemetry().steps_by_shape();
                assert_eq!(by.len(), 1);
                assert_eq!(by[0].drafted, std::array::from_fn(|p| if p < k as usize { 2 } else { 0 }));
                assert_eq!(by[0].accepted, std::array::from_fn(|p| if p < accepted { 2 } else { 0 }));
            }
        }
    }
}

#[test]
fn scoring_a_dictated_prompt_skips_masks_and_redraws() {
    // The top eight exclude every supplied ID we emit. Also try min_p and the full distribution.
    for (temperature, min_p, top_k, top, stop) in
        [(0.0, 0.0, 8, 3, false), (1.0, 0.0, 8, 3, false), (0.8, 0.02, 0, 3, false), (1.0, 0.0, 0, 3, false), (1.0, 0.0, 0, 0, false), (0.0, 0.0, 8, 3, true)]
    {
        // After a matched stop at 18, the verifier can also match draft 0 against the unused, zero-filled row.
        let text = [19, 18, if stop { 0 } else { 41 }, 15, 23, 12];
        let n = text.len() as u32;
        let count = if stop { 2 } else { text.len() };
        let run = |dictated| {
            let e = open(config(), CONTEXT as Position).unwrap();
            let req = GenerateRequest {
                constraint: Some(Box::new(Dictation::of(&text))),
                dictated,
                k: Some(2),
                stop_token_ids: stop.then_some(18).into_iter().collect(),
                logprobs: Some(top),
                sampling: crate::SamplingParams { temperature, min_p, top_k, seed: 41, ..Default::default() },
                ..GenerateRequest::greedy(vec![1], n)
            };
            let ev = e.submit(req).unwrap().collect_blocking();
            assert_eq!(emitted_tokens(&ev), text[..count]);
            assert_eq!(steps(&ev), if stop { vec![1, 1] } else { vec![1, 3, 2] });
            let mut scores = vec![];
            for event in &ev {
                if let Event::Tokens { ids, logprobs } = event {
                    let rows = logprobs.as_ref().unwrap();
                    assert_eq!(rows.len(), ids.len());
                    for (row, &id) in rows.iter().zip(ids) {
                        assert_eq!((row.token, row.top.len()), (id, top as usize));
                        let alternatives = row.top.iter().map(|&(id, p)| (id, p.to_bits())).collect::<Vec<_>>();
                        scores.push((row.token, row.logprob.to_bits(), alternatives));
                    }
                }
            }
            assert_eq!(scores.len(), count);
            let Some(Event::Finished { reason, usage, timings }) = ev.last() else { panic!("{ev:?}") };
            assert_eq!(*reason, if stop { FinishReason::Stop } else { FinishReason::Length });
            assert_eq!(usage.completion_tokens, count as u32);
            let stats = e.stats();
            assert_eq!((timings.steps, timings.mean_a, stats.forced_accepted), if stop { (1, 1.0, 1) } else { (2, 2.5, 3) });
            ((scores, *usage), (e.telemetry().live.masks.load(Ordering::Relaxed), stats.redrawn))
        };
        // Without a declared prompt length the usual constrained sampler does the work.
        let (want, work) = run(0);
        assert_eq!(work.0, if stop { 4 } else { n as u64 });
        if top_k == 8 {
            assert_eq!(work.1, count as u64);
        }
        let (got, work) = run(n);
        assert_eq!(got, want);
        assert_eq!(work, (0, 0));
    }
}

/// An answer behind a text that is dictated is free, so no token has to end it. One that is held to anything else ends
/// with a stop token or not at all, and a request for both is refused.
#[test]
fn only_behind_a_dictated_text_an_answer_goes_on_past_its_end() {
    let e = open(config(), CONTEXT as Position).unwrap();
    // The text runs up to the EOS, which is the first token of the answer.
    let text: Vec<TokenId> = (V - 4..EOS).collect();
    let n = text.len() as u32;
    let ask = |dictated: u32| GenerateRequest {
        constraint: Some(Box::new(Dictation::of(&text))),
        dictated,
        ignore_eos: true,
        ..GenerateRequest::greedy(vec![1], n + 3)
    };
    let ev = e.submit(ask(n)).unwrap().collect_blocking();
    let said = emitted_tokens(&ev);
    assert_eq!((&said[..text.len()], said.len(), finish_reason(&ev)), (&text[..], text.len() + 3, Some(FinishReason::Length)));
    assert!(said[text.len()..].contains(&EOS), "{said:?}");
    let Err(Rejected::Invalid(why)) = e.submit(ask(0)) else { panic!("it was taken") };
    assert!(why.contains("`ignore_eos`"), "{why}");
}

/// Such a request takes one row of the windows it shares with another, whose drafts go on.
#[test]
fn a_request_with_many_stop_tokens_leaves_the_others_their_windows() {
    let (gate, e) = held_at("K14", 2);
    let text: Vec<TokenId> = (2..60).collect();
    let certain = |n: u32| GenerateRequest { constraint: Some(Box::new(Dictation::of(&text))), ..GenerateRequest::greedy(vec![1], n) };
    let windows = e.submit(certain(58)).unwrap();
    gate.wait_paused();
    let stops = e.submit(GenerateRequest { stop_token_ids: (20..60).chain([9]).collect(), ..certain(30) }).unwrap();
    gate.open();
    let (windows, stops) = (windows.collect_blocking(), stops.collect_blocking());
    assert_eq!(emitted_tokens(&windows), text);
    assert_eq!((emitted_tokens(&stops), finish_reason(&stops), steps(&stops)), ((2..=9).collect(), Some(FinishReason::Stop), vec![1; 8]));
    assert_eq!([&windows, &stops].map(|ev| timings(ev).max_batch), [2, 2], "they shared programs");
    assert!(steps(&windows)[1] > 1, "{:?}", steps(&windows));
}

/// A test that fails while its engine is paused ends all the same, and says why.
#[test]
fn a_test_that_fails_at_the_gate_does_not_hang() {
    let fails = |helper: &'static str, test: fn()| {
        let (tx, ended) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(std::panic::catch_unwind(test).map_err(|why| why.downcast_ref::<&str>() == Some(&"it is wrong"))));
        let ended = ended.recv_timeout(Duration::from_secs(30));
        assert!(matches!(ended, Ok(Err(true))), "{helper}: {ended:?}");
    };
    fn fail_at(gate: &Gate, e: &Engine) {
        let _runs = e.submit(GenerateRequest::greedy(vec![1], 4)).unwrap();
        gate.wait_paused();
        panic!("it is wrong");
    }
    fails("held_at", || {
        let (gate, e) = held_at("K14", 1);
        fail_at(&gate, &e)
    });
    fails("on_demand", || {
        let (gate, _memory, e) = on_demand(16, 1, "K14");
        fail_at(&gate, &e)
    });
    fails("paged", || {
        let (gate, e) = pages::paged(4, 2);
        fail_at(&gate, &e)
    });
}

/// The time behind the first token is what is left of a request when it has waited in the queue and for its
/// prompt, and there is none of it without that token.
#[test]
fn a_request_decodes_from_its_first_token_on_however_long_it_waited() {
    let (gate, e) = held_at("K14", 1);
    let (first, waits) = (e.submit(GenerateRequest::greedy(vec![1], 1)).unwrap(), e.submit(GenerateRequest::greedy(vec![1], 4)).unwrap());
    gate.wait_paused();
    std::thread::sleep(Duration::from_millis(100));
    gate.open();
    assert_eq!(emitted_tokens(&first.collect_blocking()), [2]);
    let ev = waits.collect_blocking();
    let t = timings(&ev);
    assert_eq!(steps(&ev), [1; 4]);
    assert!(t.queue_wait >= Duration::from_millis(100) && t.ttft >= t.queue_wait, "{t:?}");
    // It has the time between any two of its tokens in it.
    assert!(t.decode > Duration::ZERO && t.decode.as_micros() as u64 >= t.itl.max, "{t:?}");
}

#[test]
fn a_request_cancelled_before_its_first_token_has_not_decoded() {
    let (gate, e) = held_at("K01", 1);
    let r = e.submit(GenerateRequest::greedy(vec![1; 40], 4)).unwrap();
    gate.wait_paused();
    r.cancel();
    gate.open();
    let ev = r.collect_blocking();
    assert_eq!((emitted_tokens(&ev).len(), finish_reason(&ev)), (0, Some(FinishReason::Cancelled)));
    assert_eq!((timings(&ev).ttft, timings(&ev).decode), (Duration::ZERO, Duration::ZERO));
}

/// `Duration::MAX` is how one says that there is none.
#[test]
fn a_shutdown_without_a_deadline_lets_the_requests_finish() {
    let (gate, e) = held_at("K14", 1);
    let r = e.submit(GenerateRequest::greedy(vec![1], 20)).unwrap();
    gate.wait_paused();
    let drained = std::thread::scope(|s| {
        // The scope waits for the drain, and that for the engine.
        let _opens = OpenOnDrop(gate.clone());
        let drain = s.spawn(|| e.drain(Duration::MAX));
        let waited = Instant::now();
        while e.health() != Health::Draining {
            assert!(waited.elapsed() < Duration::from_secs(20), "{:?}", e.health());
            std::thread::yield_now();
        }
        gate.open();
        drain.join()
    });
    assert!(matches!(drained, Ok(Ok(()))), "{drained:?}");
    let ev = r.collect_blocking();
    assert_eq!((emitted_tokens(&ev).len(), finish_reason(&ev), e.health()), (20, Some(FinishReason::Length), Health::Stopped));
}

/// The kernels of a device cannot refuse a row behind the end of a slot: they leave it out, and the request goes
/// on without what it said there.
#[test]
fn an_engine_does_not_open_over_slots_shorter_than_its_context() {
    let refused = |max_context: u32, capacity: Position| match open(EngineConfig { max_context, ..config() }, capacity) {
        Ok(_) => None,
        Err(EngineError::Config(why)) => Some(why),
        Err(other) => panic!("{other:?}"),
    };
    let why = refused(CONTEXT, 128).expect("slots of 128 tokens for a context of 256");
    assert!(why.contains("256") && why.contains("128"), "{why}");
    assert!(refused(CONTEXT, CONTEXT as Position - 1).is_some());
    assert_eq!([refused(CONTEXT, 256), refused(128, 128), refused(64, 256)], [None, None, None]);
    // The context of the model is shorter than the one asked for.
    assert_eq!((refused(1024, 256), refused(1024, 192).is_some()), (None, true));
}

/// The bytes of a chunk of memory on demand in the tests below: the KV rows of 32 positions. A slot is eight.
const CHUNK: u64 = 32 * 8;

/// An engine whose slots get their memory as their requests need it, of which no more than `chunks` chunks can
/// have any at once. It stops at its gate in front of every launch of `family`.
fn on_demand(chunks: u64, max_concurrency: u32, family: &'static str) -> (Gate, DemandMemory, GatedEngine) {
    let inner = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(move |c| c.family() == family));
    let gate = inner.gate.clone();
    let backend = DemandBackend::new(inner, CHUNK, chunks * CHUNK);
    let memory = backend.memory();
    let e = open_on(EngineConfig { max_concurrency, ..config() }, CONTEXT as Position, Box::new(backend)).unwrap();
    (gate.clone(), memory, GatedEngine::new(&gate, e))
}

/// What the engine says of itself once the request that just ended has left its thread.
fn at_rest(e: &Engine) -> Health {
    let waited = Instant::now();
    while e.health() == Health::Busy && waited.elapsed() < Duration::from_secs(10) {
        std::thread::yield_now();
    }
    e.health()
}

/// What the engine's counters say that the backend holds on demand: reserved, and with memory.
fn held(e: &Engine) -> (u64, u64) {
    let st = e.stats();
    (st.kv_on_demand_reserved_bytes, st.kv_on_demand_mapped_bytes)
}

/// How the requests ended, by their spans, in the order of the ends.
fn endings(e: &Engine) -> Vec<Ending> {
    let mut spans = vec![];
    assert_eq!(e.telemetry().ring.read_from(&mut 0, &mut spans), 0, "the ring holds them all");
    spans.iter().filter(|s| s.kind == SpanKind::Finished).map(|s| Ending::from_code(s.args[0])).collect()
}

/// Whether a request ended because its slot found no memory, and with a message that says so.
fn starved(ev: &[Event]) -> bool {
    matches!(ev.last(), Some(Event::Failed(EngineError::OutOfMemory(why))) if why.contains("no memory left") && why.contains("retry later"))
}

/// The slots of an engine are an address range, and a request brings the memory for what it reaches. One that
/// asks for nothing unusual never notices, and when it has ended its slot holds what it cached and no more.
#[test]
fn slots_on_demand_hold_what_their_requests_reached() {
    let (gate, memory, e) = on_demand(16, 1, "K14");
    gate.open();
    assert_eq!((memory.stats().reserved_bytes, memory.stats().committed_bytes), (2 * 8 * CHUNK, 0));
    assert_eq!(held(&e), (2 * 8 * CHUNK, 0), "the counters have it before the first request");
    let prompt: Vec<TokenId> = (0..40).map(|i| 50 - i).collect();
    let ev = e.submit(GenerateRequest::greedy(prompt.clone(), 12)).unwrap().collect_blocking();
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((12..24).collect(), Some(FinishReason::Length)));
    // 52 positions: two chunks. While it ran the slot had more, for there was plenty; the other slot had none.
    let st = memory.stats();
    assert_eq!((st.committed_bytes, st.commits_refused), (2 * CHUNK, 0));
    assert!(st.peak_committed_bytes <= 8 * CHUNK && st.chunks_released > 0, "{st:?}");
    assert_eq!((at_rest(&e), held(&e)), (Health::Ready, (2 * 8 * CHUNK, 2 * CHUNK)), "and what the slot gave back is gone from them");
    // The conversation goes on in it, and another one begins beside it.
    let longer: Vec<TokenId> = prompt.iter().copied().chain(12..40).collect();
    let ev = e.submit(GenerateRequest::greedy(longer, 4)).unwrap().collect_blocking();
    assert_eq!(emitted_tokens(&ev), [40, 41, 42, 43]);
    let ev = e.submit(GenerateRequest::greedy(vec![1, 30], 3)).unwrap().collect_blocking();
    assert_eq!(emitted_tokens(&ev), [31, 32, 33]);
    assert_eq!((memory.stats().committed_bytes, e.stats().out_of_memory, at_rest(&e)), (4 * CHUNK, 0, Health::Ready));
    assert_eq!(held(&e).1, 4 * CHUNK);
}

/// The machine has memory for 64 positions, and a prompt is longer. Its request hears so and ends; nothing else
/// does, and the next request takes the memory that the failed one left in its slot.
#[test]
fn a_prompt_that_finds_no_memory_fails_alone() {
    let (gate, memory, e) = on_demand(2, 1, "K14");
    gate.open();
    let long: Vec<TokenId> = (0..100).map(|i| 1 + i % 50).collect();
    let ev = e.submit(GenerateRequest::greedy(long.clone(), 4)).unwrap().collect_blocking();
    assert!(starved(&ev) && emitted_tokens(&ev).is_empty(), "{ev:?}");
    let (st, mem) = (e.stats(), memory.stats());
    assert_eq!((at_rest(&e), st.out_of_memory, st.numeric_faults), (Health::Ready, 1, 0));
    assert_eq!((st.failed, st.refused), (1, 1), "no fault ended it");
    assert_eq!(endings(&e), [Ending::Rejected], "nor do its spans say so");
    assert_eq!(crate::telemetry::LossReason::ALL.map(|why| e.telemetry().read_tokens(why)), [0; 7], "what it read counts for nothing");
    assert!(mem.commits_refused > 0 && mem.peak_committed_bytes == 2 * CHUNK, "{mem:?}");
    // The four passes that found memory are a cache like any other, and the first to give it back.
    let ev = e.submit(GenerateRequest::greedy(vec![1], 12)).unwrap().collect_blocking();
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((2..14).collect(), Some(FinishReason::Length)));
    assert!(memory.stats().chunks_released >= 2, "{:?}", memory.stats());
    // It fails every time, and the engine is none the worse for it.
    for n in 2..5 {
        let ev = e.submit(GenerateRequest::greedy(long.clone(), 4)).unwrap().collect_blocking();
        assert!(starved(&ev), "{ev:?}");
        let ev = e.submit(GenerateRequest::greedy(vec![1, 20], 5)).unwrap().collect_blocking();
        assert_eq!(emitted_tokens(&ev), [21, 22, 23, 24, 25]);
        assert_eq!((at_rest(&e), e.stats().out_of_memory), (Health::Ready, n));
    }
    assert!(memory.stats().peak_committed_bytes <= 2 * CHUNK);
}

/// Two requests decode in the same programs, and one of them grows past what the machine has. It ends with
/// what it said so far; the other says all it was asked for, in a slot whose memory nobody took, and the next
/// request finds an engine that is ready.
#[test]
fn a_request_that_outgrows_the_memory_leaves_its_neighbour_alone() {
    let (gate, memory, e) = on_demand(3, 2, "K14");
    // The neighbour never needs more than its first chunk.
    let neighbour = e.submit(GenerateRequest::greedy(vec![40], 14)).unwrap();
    gate.wait_paused();
    assert_eq!((memory.stats().committed_bytes, held(&e).1), (CHUNK, CHUNK), "the counters follow a request that runs");
    // The other one has the two chunks that are left, and its answer would need a third.
    let prompt: Vec<TokenId> = (0..40).map(|i| 1 + i % 5).collect();
    let outgrows = e.submit(GenerateRequest::greedy(prompt, 50)).unwrap();
    gate.open();
    let (outgrows, neighbour) = (outgrows.collect_blocking(), neighbour.collect_blocking());
    assert!(starved(&outgrows), "{outgrows:?}");
    // It ends where the memory does, having said what it could: the client has those tokens.
    let said = emitted_tokens(&outgrows);
    assert!(!said.is_empty() && said.len() < 24 && said == (6..6 + said.len() as TokenId).collect::<Vec<_>>(), "{said:?}");
    assert_eq!((emitted_tokens(&neighbour), finish_reason(&neighbour)), ((41..55).collect(), Some(FinishReason::Length)));
    assert_eq!(timings(&neighbour).max_batch, 2, "they shared programs");
    let (st, mem) = (e.stats(), memory.stats());
    assert_eq!((at_rest(&e), st.out_of_memory), (Health::Ready, 1));
    assert!(mem.commits_refused > 0 && mem.peak_committed_bytes == 3 * CHUNK && mem.committed_bytes <= 3 * CHUNK, "{mem:?}");
    assert_eq!(held(&e).1, memory.stats().committed_bytes);
    let ev = e.submit(GenerateRequest::greedy(vec![20], 5)).unwrap().collect_blocking();
    assert_eq!((emitted_tokens(&ev), finish_reason(&ev)), ((21..26).collect(), Some(FinishReason::Length)));
    assert_eq!((at_rest(&e), e.stats().out_of_memory), (Health::Ready, 1));
}

/// Clients that come and leave at any moment, for two slots that have memory for little more than one of them. Whoever
/// stays hears what the model says, or that there is no memory, and nobody else notices; every request is counted
/// once, as what it was; and in the end one that needs a whole slot finds the memory for it.
#[test]
fn requests_that_leave_or_starve_change_nothing_for_the_others() {
    const CLIENTS: u32 = 6;
    const ROUNDS: u32 = 60;
    let (gate, memory, e) = on_demand(9, 2, "K14");
    gate.open();
    let told = std::sync::Mutex::new([0u64; 3]);
    std::thread::scope(|s| {
        for client in 0..CLIENTS {
            let (e, told) = (&e, &told);
            s.spawn(move || {
                for round in 0..ROUNDS {
                    let dice = (client * ROUNDS + round).wrapping_mul(2_654_435_769);
                    let (last, n) = (1 + dice % 40, 1 + (dice >> 8) % 20);
                    let prompt = (0..(dice >> 16) % 220).map(|i| 1 + (i + client) % 50).chain([last]).collect();
                    let whole: Vec<TokenId> = (last + 1..=last + n).collect();
                    let mut g = e.submit(GenerateRequest::greedy(prompt, n)).unwrap();
                    let mut ev = vec![];
                    let leaves = match round % 5 {
                        1 => {
                            drop(g);
                            continue;
                        }
                        2 => true,
                        3 => {
                            ev.extend(g.next_blocking());
                            ev.extend(g.next_blocking());
                            true
                        }
                        _ => false,
                    };
                    if leaves {
                        g.cancel();
                    }
                    ev.extend(std::iter::from_fn(|| g.next_blocking()));
                    let (said, what) = (emitted_tokens(&ev), format!("client {client}, round {round}"));
                    let how = match finish_reason(&ev) {
                        Some(FinishReason::Length) => 0,
                        Some(FinishReason::Cancelled) if leaves => 1,
                        None if starved(&ev) => 2,
                        _ => panic!("{what}: {ev:?}"),
                    };
                    assert!(if how == 0 { said == whole } else { whole.starts_with(&said) }, "{what}: {said:?}");
                    told.lock().unwrap()[how] += 1;
                }
            });
        }
    });
    // Those that are dropped may still run.
    let waited = Instant::now();
    while (e.stats().active, e.stats().queued) != (0, 0) && waited.elapsed() < Duration::from_secs(10) {
        std::thread::yield_now();
    }
    let (st, [whole, left, starved_ones]) = (e.stats(), told.into_inner().unwrap());
    assert!(whole > 10 && left > 10 && starved_ones > 10, "{whole} said it all, {left} left, {starved_ones} found no memory");
    assert_eq!((st.submitted, st.completed + st.cancelled + st.failed), ((CLIENTS * ROUNDS) as u64, (CLIENTS * ROUNDS) as u64), "{st:?}");
    assert!(st.completed >= whole && st.cancelled >= left && st.failed >= starved_ones, "{st:?}");
    assert_eq!((st.failed, st.failed), (st.refused, st.out_of_memory), "no fault ended any");
    let ended = endings(&e);
    let of = |how: Ending| ended.iter().filter(|e| **e == how).count() as u64;
    assert_eq!([Ending::Length, Ending::Cancelled, Ending::Rejected].map(of), [st.completed, st.cancelled, st.failed]);
    assert_eq!((at_rest(&e), held(&e).1), (Health::Ready, memory.stats().committed_bytes));
    let ev = e.submit(GenerateRequest::greedy(vec![1; 240], 10)).unwrap().collect_blocking();
    assert_eq!(emitted_tokens(&ev), (2..12).collect::<Vec<_>>());
}

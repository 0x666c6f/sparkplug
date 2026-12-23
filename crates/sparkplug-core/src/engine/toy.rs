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
use crate::testing::{Gate, InterposedBackend, OpenOnDrop, SharedBackend};
use crate::weights::{HostRegion, MetaKind, Residency, TensorFormat, TensorRole, TensorView};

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
    fn new() -> Counting {
        let spec = ArchSpec {
            name: "counting",
            vocab_size: V,
            d_model: V,
            n_blocks: 0,
            max_context: CONTEXT,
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
    let arch = Arc::new(Counting::new());
    let slots = PoolConfig { slots: 2, capacity_tokens: capacity, checkpoint_budget: 0, turn_keep: 0 };
    let pool = Box::new(HostStatePool::new(arch.state_geometry(), slots, backend.as_mut()).unwrap());
    Engine::open(cfg, EngineParts { arch, weights: Arc::new(Tables::new()), backend, pool })
}

fn open(cfg: EngineConfig, capacity: Position) -> Result<Engine, EngineError> {
    open_on(cfg, capacity, Box::new(SharedBackend::new()))
}

/// An engine that stops at its gate in front of every launch of `family`, until the test lets it go on.
fn held_at(family: &'static str, max_concurrency: u32) -> (OpenOnDrop, Gate, Engine) {
    let backend = InterposedBackend::new(SharedBackend::new()).pause_on(Box::new(move |c| c.family() == family));
    let gate = backend.gate.clone();
    (OpenOnDrop(gate.clone()), gate, open_on(EngineConfig { max_concurrency, ..config() }, CONTEXT as Position, Box::new(backend)).unwrap())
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
    assert_eq!(e.stats().prefill_passes, 3);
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
        let certain = |r: &GenerateRequest| GenerateRequest { constraint: Some(Box::new(Dictation::of(&(2..32).collect::<Vec<_>>()))), ..r.clone() };
        let requests = if ignore_eos { vec![plain, logprobs] } else { vec![certain(&plain), certain(&logprobs), plain, logprobs] };
        for r in requests {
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

/// Such a request takes one row of the windows it shares with another, whose drafts go on.
#[test]
fn a_request_with_many_stop_tokens_leaves_the_others_their_windows() {
    let (_opens, gate, e) = held_at("K14", 2);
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

/// The time behind the first token is what is left of a request when it has waited in the queue and for its
/// prompt, and there is none of it without that token.
#[test]
fn a_request_decodes_from_its_first_token_on_however_long_it_waited() {
    let (_opens, gate, e) = held_at("K14", 1);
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
    let (_opens, gate, e) = held_at("K01", 1);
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
    let (_opens, gate, e) = held_at("K14", 1);
    let r = e.submit(GenerateRequest::greedy(vec![1], 20)).unwrap();
    gate.wait_paused();
    let drained = std::thread::scope(|s| {
        let drain = s.spawn(|| e.drain(Duration::MAX));
        while e.health() != Health::Draining {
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

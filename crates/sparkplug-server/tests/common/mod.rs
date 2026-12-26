//! The rig of the server's A-tests: a real engine on the tiny fixture (reference backend, CPU),
//! the fixture's Tekken tokenizer, and — for tests that choose what the model says — a scripted
//! token source behind the same HTTP layer. [`native`] has the control tokens and the chat format of
//! another model instead.
#![allow(dead_code)]
use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use sparkplug_core::backend::{Backend, KernelCall, SpkStepCtl, CTL_NUMERIC_FAULT};
use sparkplug_core::engine::request::{TokenLogprobs, Usage};
use sparkplug_core::engine::{
    Engine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, HeadConfig, HostDrafterFactory, KPolicy, Predicted, RouterConfig,
    Timings, DEFAULT_MAX_NEW_PICTURES, DEFAULT_PICTURE_CACHE,
};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::bf16_slice_to_f32;
use sparkplug_core::reference::vision::VisionEncoderWeights;
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_core::state::KvPoolConfig;
use sparkplug_core::testing::{scripted_generation, AfterLaunch, CallFilter, Gate, InterposedBackend, OpenOnDrop, ScriptedGeneration};
use sparkplug_core::weights::{WeightStore, LAYER_GLOBAL};
use sparkplug_core::{ByteTokenizer, HostStatePool, ModelArch, PoolConfig, Rejected, RetentionLimits, Tokenizer};
use sparkplug_format::convert::vision::roles;
use sparkplug_format::fixture::vision;
use sparkplug_format::{MemStore, Tekken};
use sparkplug_server::template::{Rendered, Segment};
use sparkplug_server::{router, AppState, ChatFormat, Grammar, Guard, ServerConfig, TokenSource};
use tower::ServiceExt;

/// The bytes of the tiny artifact, converted once per test binary.
pub fn artifact() -> &'static [u8] {
    static A: OnceLock<Vec<u8>> = OnceLock::new();
    A.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, r) = sparkplug_format::fixture::build_artifact(dir.path(), 7, RecipeId::W25_INT4_MXFP8).unwrap();
        std::fs::read(r.output).unwrap()
    })
}

/// [`artifact`] with an image encoder, and the three tokens of a picture in its tokenizer.
pub fn artifact_with_vision() -> &'static [u8] {
    static A: OnceLock<Vec<u8>> = OnceLock::new();
    A.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (_, r) = vision::build_artifact(dir.path(), 7, true).unwrap();
        std::fs::read(r.output).unwrap()
    })
}

/// Opens the image encoder of [`artifact_with_vision`] for pictures of up to `max_patches` patches.
pub fn open_pictures(store: &MemStore, reference: &mut ReferenceBackend, max_patches: usize) {
    let tensors = roles(&vision::config()).into_iter().map(|(role, layer)| {
        let layer = (layer != LAYER_GLOBAL).then_some(layer);
        bf16_slice_to_f32(store.tensor(role, layer).unwrap().host)
    });
    let encoder = VisionEncoderWeights::of(&vision::config(), tensors.collect()).unwrap();
    reference.open_pictures(vision::config(), encoder, max_patches).unwrap();
}

pub struct EngineOptions {
    /// The model with its image encoder, open for so many patches a picture: four are a token.
    pub pictures: Option<usize>,
    /// The bytes of rows that are kept of pictures, and the pictures that the encoder reads for one request.
    pub picture_cache: u64,
    pub max_new_pictures: u32,
    /// The bytes that the prefix cache has for checkpoints.
    pub checkpoints: u64,
    pub slots: u32,
    /// The positions of the KV pool that the slots share; 0 where each has an arena.
    pub kv_pool: u64,
    pub quantum: u32,
    pub max_context: u32,
    pub max_concurrency: u32,
    pub queue_capacity: usize,
    pub pause_on: Option<CallFilter>,
    pub fail_on: Option<CallFilter>,
    /// Sees every launch that ran, and the backend it ran on.
    pub after: Option<AfterLaunch>,
    /// A host drafter (`Engine::open_with_drafter`).
    pub host: Option<HostDrafterFactory>,
    /// The K of a request that names none, and who picks another for its steps.
    pub k: u8,
    pub k_policy: KPolicy,
    /// What the pool grants of the hints of requests.
    pub retention: RetentionLimits,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            pictures: None,
            picture_cache: DEFAULT_PICTURE_CACHE,
            max_new_pictures: DEFAULT_MAX_NEW_PICTURES,
            checkpoints: 8 << 20,
            slots: 2,
            kv_pool: 0,
            quantum: KvPoolConfig::of(0).quantum,
            max_context: 1024,
            max_concurrency: 2,
            queue_capacity: 8,
            pause_on: None,
            fail_on: None,
            after: None,
            host: None,
            k: 0,
            k_policy: KPolicy::default(),
            retention: RetentionLimits::default(),
        }
    }
}

/// A filter matching the first launch of each decode step (K01 reading the step control block).
pub fn decode_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids == 0))
}

/// A filter matching the first launch of each prefill pass.
pub fn prefill_start() -> CallFilter {
    Box::new(|c: &KernelCall<'_>| matches!(c, KernelCall::EmbedGather(a) if a.ids != 0))
}

/// A head that finds no numbers among the logits of an entry if `whose` says so of its control block: it raises
/// NUMERIC_FAULT there.
pub fn no_numbers(mut whose: impl FnMut(&SpkStepCtl) -> bool + Send + 'static) -> AfterLaunch {
    Box::new(move |call: &KernelCall<'_>, backend: &mut dyn Backend| {
        let KernelCall::HeadScreen(a) = call else { return };
        let entries = if a.ctl == 0 { 0 } else { a.rows.checked_div(a.entry_rows).unwrap_or(1) as u64 };
        for at in (0..entries).map(|e| a.ctl + e * SpkStepCtl::BYTES as u64) {
            let mut bytes = [0; SpkStepCtl::BYTES];
            backend.read(at, &mut bytes).unwrap();
            let mut ctl = SpkStepCtl::from_bytes(&bytes);
            if whose(&ctl) {
                ctl.flags_out |= CTL_NUMERIC_FAULT;
                backend.write(at, &ctl.to_bytes()).unwrap();
            }
        }
    })
}

/// A tiny-fixture engine on the reference backend, its tokenizer, and the gate of `pause_on`.
pub fn engine(o: EngineOptions) -> (Arc<Engine>, Tekken, Gate) {
    engine_from_artifact(if o.pictures.is_some() { artifact_with_vision() } else { artifact() }, o)
}

/// The same reference rig with caller-supplied synthetic artifact bytes.
pub fn engine_from_artifact(bytes: &[u8], o: EngineOptions) -> (Arc<Engine>, Tekken, Gate) {
    let store = Arc::new(MemStore::from_bytes(bytes).unwrap());
    let tokenizer = Tekken::from_store(store.as_ref()).unwrap();
    let arch = sparkplug_models::arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    let mut reference = ReferenceBackend::new();
    if let Some(max_patches) = o.pictures {
        open_pictures(&store, &mut reference, max_patches);
    }
    let pool_cfg = PoolConfig { slots: o.slots, capacity_tokens: o.max_context as u64, checkpoint_budget: o.checkpoints, turn_keep: 4 };
    let pool = match o.kv_pool {
        0 => HostStatePool::new(arch.state_geometry(), pool_cfg, &mut reference),
        positions => HostStatePool::shared(arch.state_geometry(), pool_cfg, KvPoolConfig { quantum: o.quantum, ..KvPoolConfig::of(positions) }, &mut reference),
    };
    let pool = pool.unwrap().with_retention(o.retention);
    let mut backend = InterposedBackend::new(reference);
    if let Some(f) = o.pause_on {
        backend = backend.pause_on(f);
    }
    if let Some(f) = o.fail_on {
        backend = backend.fail_on(f);
    }
    if let Some(f) = o.after {
        backend = backend.after(f);
    }
    let gate = backend.gate.clone();
    let backend: Box<dyn Backend> = Box::new(backend);
    // The full head, and K = 0 unless a test says otherwise: these tests are about the HTTP contract of
    // exact decode; the drafter and the screen have their own (sparkplug-models/tests).
    let cfg = EngineConfig {
        max_context: o.max_context,
        max_concurrency: o.max_concurrency,
        queue_capacity: o.queue_capacity,
        default_k: o.k,
        k_policy: o.k_policy,
        picture_cache: o.picture_cache,
        max_new_pictures: o.max_new_pictures,
        head: HeadConfig { screen: false, ..Default::default() },
        ..Default::default()
    };
    let engine = Engine::open_with_drafter(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }, o.host).unwrap();
    (Arc::new(engine), tokenizer, gate)
}

pub fn server_config() -> ServerConfig {
    ServerConfig { served_model_names: vec!["spark".into(), "nemochonk-nano".into()], artifact_uuid: "3f9a1c2e77aa4b1c".into(), ..Default::default() }
}

/// What the scripted model says for one request.
#[derive(Debug, Clone, Default)]
pub struct Script {
    /// The token ids of each step (one `Tokens` event each).
    pub steps: Vec<Vec<TokenId>>,
    /// Reported as restored from the prefix cache.
    pub cached_tokens: u32,
    /// Reported of the request's prediction.
    pub predicted: Predicted,
}

/// A token source that plays scripts with the engine's rules: it stops after the EOS, at
/// `max_new_tokens` (`length`), or when the script ends (`length`, as if the context were full).
pub struct Scripted {
    eos: TokenId,
    vocab: u32,
    scripts: Mutex<VecDeque<Script>>,
    usual: Mutex<Script>,
    /// Every request submitted, in order.
    pub requests: Mutex<Vec<GenerateRequest>>,
    /// What the client of each of them predicted, as tokens.
    pub predictions: Mutex<Vec<Vec<TokenId>>>,
    reject: Mutex<Option<Rejected>>,
    manual: Mutex<bool>,
    /// The feeding ends of generations submitted in manual mode.
    pub held: Mutex<Vec<ScriptedGeneration>>,
    next_id: AtomicU64,
}

impl Scripted {
    pub fn new(eos: TokenId, vocab: u32) -> Scripted {
        Scripted {
            eos,
            vocab,
            scripts: Mutex::default(),
            usual: Mutex::new(Script { steps: vec![vec![eos]], ..Default::default() }),
            requests: Mutex::default(),
            predictions: Mutex::default(),
            reject: Mutex::default(),
            manual: Mutex::new(false),
            held: Mutex::default(),
            next_id: AtomicU64::new(1),
        }
    }

    /// Queues the script of the next request.
    pub fn script(&self, steps: Vec<Vec<TokenId>>) {
        self.scripts.lock().unwrap().push_back(Script { steps, ..Default::default() });
    }

    /// The script of every request for which none is queued: without it the model says nothing.
    pub fn usually(&self, steps: Vec<Vec<TokenId>>) {
        self.usual.lock().unwrap().steps = steps;
    }

    pub fn script_cached(&self, steps: Vec<Vec<TokenId>>, cached_tokens: u32) {
        self.scripts.lock().unwrap().push_back(Script { steps, cached_tokens, ..Default::default() });
    }

    /// [`script`](Self::script), for a request whose prediction had so many tokens of the answer, and so
    /// many others.
    pub fn script_predicted(&self, steps: Vec<Vec<TokenId>>, accepted: u32, rejected: u32) {
        self.scripts.lock().unwrap().push_back(Script { steps, predicted: Predicted { accepted, rejected }, ..Default::default() });
    }

    /// The next submission is refused.
    pub fn reject_next(&self, r: Rejected) {
        *self.reject.lock().unwrap() = Some(r);
    }

    /// From now on a submission plays nothing: the test feeds its events through `held`.
    pub fn manual(&self) {
        *self.manual.lock().unwrap() = true;
    }

    /// The request the server submitted last.
    pub fn last(&self) -> GenerateRequest {
        self.requests.lock().unwrap().last().cloned().expect("a request was submitted")
    }

    /// The feeding end of the `i`-th manual generation, once it was submitted.
    pub async fn feed(&self, i: usize) -> tokio::sync::mpsc::Sender<Event> {
        until(&format!("generation {i} is submitted"), || self.held.lock().unwrap().len() > i).await;
        self.held.lock().unwrap()[i].events.clone()
    }

    /// Waits until the consumer of the `i`-th manual generation cancelled it.
    pub async fn cancelled(&self, i: usize) -> bool {
        until(&format!("generation {i} is cancelled"), || self.held.lock().unwrap().get(i).is_some_and(ScriptedGeneration::cancelled)).await;
        true
    }

    /// The deterministic log-probabilities the script reports for the `index`-th emitted token.
    pub fn logprob(index: u32) -> f32 {
        -0.25 * (index + 1) as f32
    }

    fn play(&self, req: &GenerateRequest, script: &Script, feed: &ScriptedGeneration) {
        let send = |e: Event| feed.events.try_send(e).expect("the script fits the channel");
        let prompt_tokens = req.prompt.len() as u32;
        send(Event::Started { prompt_tokens, cached_tokens: script.cached_tokens, queue_wait: Duration::ZERO });
        let mut stops = req.stop_token_ids.to_vec();
        if !req.ignore_eos {
            stops.push(self.eos);
        }
        let (mut emitted, mut reason) = (0u32, FinishReason::Length);
        'steps: for step in &script.steps {
            let mut ids = vec![];
            let mut logprobs = vec![];
            let mut stop = false;
            for &id in step {
                if emitted == req.max_new_tokens {
                    break;
                }
                ids.push(id);
                if let Some(n) = req.logprobs {
                    let lp = Scripted::logprob(emitted);
                    let top = (0..n as u32).map(|j| ((id + j) % self.vocab, lp - j as f32)).collect();
                    logprobs.push(TokenLogprobs { token: id, logprob: lp, top });
                }
                emitted += 1;
                if stops.contains(&id) {
                    stop = true;
                    break;
                }
            }
            if !ids.is_empty() {
                send(Event::Tokens { ids: ids.into_iter().collect(), logprobs: req.logprobs.map(|_| logprobs) });
            }
            if stop {
                reason = FinishReason::Stop;
                break 'steps;
            }
            if emitted == req.max_new_tokens {
                break 'steps;
            }
        }
        let usage = Usage {
            prompt_tokens,
            completion_tokens: emitted,
            cached_tokens: script.cached_tokens,
            accepted_prediction_tokens: script.predicted.accepted,
            rejected_prediction_tokens: script.predicted.rejected,
        };
        send(Event::Finished { reason, usage, timings: Timings::default() });
    }
}

impl TokenSource for Scripted {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        self.submit_predicted(req, &[])
    }

    fn submit_predicted(&self, req: GenerateRequest, prediction: &[TokenId]) -> Result<Generation, Rejected> {
        if let Some(r) = self.reject.lock().unwrap().take() {
            return Err(r);
        }
        let (generation, feed) = scripted_generation(self.next_id.fetch_add(1, Ordering::SeqCst), 4096);
        self.requests.lock().unwrap().push(req.clone());
        self.predictions.lock().unwrap().push(prediction.to_vec());
        if *self.manual.lock().unwrap() {
            self.held.lock().unwrap().push(feed);
        } else {
            let script = self.scripts.lock().unwrap().pop_front().unwrap_or_else(|| self.usual.lock().unwrap().clone());
            self.play(&req, &script, &feed);
        }
        Ok(generation)
    }
}

/// A server and what a test needs to talk to it and to look behind it.
pub struct Rig<T = Tekken> {
    /// Dropped before the engine, which waits for its thread.
    _gate_opens: OpenOnDrop,
    pub app: axum::Router,
    pub state: AppState,
    pub engine: Arc<Engine>,
    pub tok: T,
    pub source: Arc<Scripted>,
    pub gate: Gate,
    /// The special tokens by id.
    names: &'static [&'static str],
}

/// A server whose chat completions come from scripts.
pub fn scripted(cfg: ServerConfig) -> Rig {
    scripted_over(cfg, EngineOptions::default())
}

/// [`scripted`] with a choice of the engine behind it, whose health the server reports.
pub fn scripted_over(cfg: ServerConfig, o: EngineOptions) -> Rig {
    let names = names(&o);
    let (engine, tok, gate) = engine(o);
    with_script(cfg, engine, tok, gate, names)
}

/// The control tokens of the fixture by id.
fn names(o: &EngineOptions) -> &'static [&'static str] {
    if o.pictures.is_some() {
        &vision::VISION_SPECIALS
    } else {
        &sparkplug_format::fixture::SPECIALS
    }
}

/// [`scripted_over`] with this tokenizer, whose control tokens are `names` by id.
pub fn with_script<T: Tokenizer + Clone + 'static>(cfg: ServerConfig, engine: Arc<Engine>, tok: T, gate: Gate, names: &'static [&'static str]) -> Rig<T> {
    let info = engine.info();
    let source = Arc::new(Scripted::new(info.eos, info.vocab_size));
    let state = AppState::with_source(engine.clone(), source.clone(), Arc::new(tok.clone()), cfg);
    Rig { _gate_opens: OpenOnDrop(gate.clone()), app: router(state.clone()), state, engine, tok, source, gate, names }
}

/// A server for a model with a chat format of its own, whose answers come from scripts. Its tokens are
/// the control tokens of the format and the bytes.
pub fn native(grammar: Grammar, cfg: ServerConfig) -> Rig<ByteTokenizer> {
    // The engine's EOS is token 2.
    let names: &[&str] = match grammar {
        Grammar::Qwen4 => &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"],
        Grammar::MuseGlimmer => &["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|start|>", "<|message|>", "<|eom|>"],
    };
    let tok = ByteTokenizer { n_special: names.len() as u32, specials: names.iter().map(|s| s.to_string()).collect() };
    let (engine, _, gate) = engine(EngineOptions::default());
    with_script(ServerConfig { format: Some(small_format(grammar)), ..cfg }, engine, tok, gate, names)
}

/// The renderers of the native formats are in another crate and have their tests there. This one stands
/// in for them: the marks around a message, what is in it, the names of the tools, the end of the prompt,
/// and refusals.
fn small_format(grammar: Grammar) -> ChatFormat {
    let (before, between, after): (&[&str], &str, &[&str]) = match grammar {
        Grammar::Qwen4 => (&["<|im_start|>"], "\n", &["<|im_end|>"]),
        Grammar::MuseGlimmer => (&["<|start|>"], "<|message|>", &["<|eot|>"]),
    };
    let marks = ["<|im_start|>", "<|im_end|>", "<|start|>", "<|message|>", "<|eot|>", "<think>", "</think>", "<|begin_of_text|>"];
    ChatFormat::new(grammar, move |text| {
        let request: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let mut segments = vec![];
        let mut write = |item: &str| {
            segments.push(marks.iter().find(|m| **m == item).map_or_else(|| Segment::Text(item.to_owned()), |m| Segment::Special(m)));
        };
        if grammar == Grammar::MuseGlimmer {
            write("<|begin_of_text|>");
        }
        let mut message = |role: &str, text: &str| {
            before.iter().for_each(|mark| write(mark));
            write(role);
            write(between);
            write(text);
            after.iter().for_each(|mark| write(mark));
        };
        if let Some(tools) = request["tools"].as_array() {
            let names: Vec<&str> = tools.iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
            if names.contains(&"unspeakable") {
                return Err("a tool cannot be called that".into());
            }
            // With all that was said of them.
            message("system", &format!("tools: {}, {}", names.join(", "), request["tools"]));
        }
        for m in request["messages"].as_array().ok_or("no messages")? {
            let role = m["role"].as_str().filter(|role| ["system", "developer", "user", "assistant", "tool"].contains(role));
            let mut text = m["reasoning_content"].as_str().map(|t| format!("({t})")).unwrap_or_default();
            match &m["content"] {
                Value::String(content) => text.push_str(content),
                Value::Array(parts) => parts.iter().for_each(|p| text.push_str(p["text"].as_str().unwrap_or("?"))),
                _ => {}
            }
            for call in m["tool_calls"].as_array().into_iter().flatten() {
                text.push_str(&format!("{}: {}({})", call["id"], call["function"]["name"], call["function"]["arguments"]));
            }
            text.push_str(&m["tool_call_id"].as_str().map(|id| format!(" for {id}")).unwrap_or_default());
            message(role.ok_or_else(|| format!("no such message: {m}"))?, &text);
        }
        let known = ["current_date", "add_generation_prompt"];
        if let Some((name, _)) = request["chat_template_kwargs"].as_object().and_then(|all| all.iter().find(|(name, _)| !known.contains(&name.as_str()))) {
            return Err(format!("no such switch: {name}"));
        }
        let effort = request["reasoning_effort"].as_str().unwrap_or("high");
        if !["low", "high", "off"].contains(&effort) {
            return Err(format!("no such effort: {effort}"));
        }
        before.iter().for_each(|mark| write(mark));
        write("assistant");
        if grammar == Grammar::Qwen4 {
            write("\n");
            write("<think>");
            if effort == "off" {
                write("</think>");
            }
        }
        Ok(Rendered { segments })
    })
}

/// What a model says in its own format: an answer after some reasoning, and one with two calls.
pub fn answers(grammar: Grammar) -> [Vec<Vec<&'static str>>; 2] {
    match grammar {
        Grammar::Qwen4 => [
            vec![vec!["Two pl"], vec!["us two.", "</think>", "It is"], vec![" four.", "<|im_end|>"]],
            vec![
                vec!["I need it.", "</think>", "Let me see.", "<tool_call>", "\n<function=ed"],
                vec!["it>\n<parameter=path>\n75"],
                vec!["001\n</parameter>\n<parameter=line>\n1", "2\n</parameter>\n</function>\n", "</tool_call>", "\n", "<tool_call>"],
                vec!["\n<function=now>\n</function>\n", "</tool_call>", "<|im_end|>"],
            ],
        ],
        Grammar::MuseGlimmer => [
            vec![
                vec![" to=se"],
                vec!["lf", "<|message|>", "Two plus two.", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "It is"],
                vec![" four.", "<|eot|>"],
            ],
            vec![
                vec![" to=self", "<|message|>", "I need it.", "<|eom|>", "<|start|>", "assistant to=commentary", "<|message|>", "Let me see."],
                vec!["<|eom|>", "<|start|>", "assistant to=edit", "<|message|>", "<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:para"],
                vec![
                    "meter name=\"path\">75001</atem:parameter>\n<atem:parameter name=\"line\">1",
                    "2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                ],
                vec![
                    "<|eom|>",
                    "<|start|>",
                    "assistant to=now",
                    "<|message|>",
                    "<atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>",
                    "<|eot|>",
                ],
            ],
        ],
    }
}

pub fn script<'a>(steps: &'a [Vec<&'static str>]) -> Vec<&'a [&'static str]> {
    steps.iter().map(Vec::as_slice).collect()
}

/// The formats besides Mistral's.
pub const FORMATS: [Grammar; 2] = [Grammar::Qwen4, Grammar::MuseGlimmer];

/// A server over the real engine.
pub fn real(cfg: ServerConfig, o: EngineOptions) -> Rig {
    guarded(cfg, o, |guard| guard)
}

/// [`real`] with a say in what stands between the server and the engine.
pub fn guarded(cfg: ServerConfig, o: EngineOptions, with: impl FnOnce(Guard) -> Guard) -> Rig {
    let cfg = ServerConfig { max_concurrency: o.max_concurrency, ..cfg };
    let names = names(&o);
    let (engine, tok, gate) = engine(o);
    let info = engine.info();
    let state = AppState::guarded(Arc::new(with(Guard::new(engine.clone()))), Arc::new(tok.clone()), cfg);
    let source = Arc::new(Scripted::new(info.eos, info.vocab_size));
    Rig { _gate_opens: OpenOnDrop(gate.clone()), app: router(state.clone()), state, engine, tok, source, gate, names }
}

impl<T: Tokenizer> Rig<T> {
    /// Token ids of a script: an item that names a special token is that token, anything else is
    /// tokenised as text.
    pub fn ids(&self, items: &[&str]) -> Vec<TokenId> {
        let mut out = vec![];
        for item in items {
            match self.tok.special(item) {
                Some(id) => out.push(id),
                None => self.tok.encode(item, &mut out),
            }
        }
        out
    }

    /// The tokens of `text`, even where it spells a special token.
    pub fn tok_text(&self, text: &str) -> Vec<TokenId> {
        let mut out = vec![];
        self.tok.encode(text, &mut out);
        out
    }

    /// The special token `name`.
    pub fn tok_id(&self, name: &str) -> TokenId {
        self.tok.special(name).unwrap_or_else(|| panic!("no special token {name}"))
    }

    /// The token that is the single byte `b`.
    pub fn byte(&self, b: u8) -> TokenId {
        (0..self.tok.vocab_size()).find(|&id| self.tok.token_bytes(id) == [b]).unwrap_or_else(|| panic!("no token for byte {b:#04x}"))
    }

    /// One step per inner list.
    pub fn steps(&self, steps: &[&[&str]]) -> Vec<Vec<TokenId>> {
        steps.iter().map(|s| self.ids(s)).collect()
    }

    /// Queues a script: one step per inner list.
    pub fn say(&self, steps: &[&[&str]]) {
        self.source.script(self.steps(steps));
    }

    /// A prompt as the template writes it, from the same notation as scripts.
    pub fn prompt(&self, items: &[&str]) -> Vec<TokenId> {
        self.ids(items)
    }

    /// Token ids back to text, special tokens by name.
    pub fn show(&self, ids: &[TokenId]) -> String {
        let mut out = String::new();
        let mut d = self.tok.decode_stream();
        for &id in ids {
            if self.tok.is_special(id) {
                out.push_str(&d.finish());
                out.push_str(self.names[id as usize]);
            } else {
                out.push_str(&d.push(id));
            }
        }
        out.push_str(&d.finish());
        out
    }

    pub async fn post(&self, body: &str) -> (StatusCode, Value) {
        self.post_to(CHAT, body).await
    }

    /// A non-streaming completion that must succeed.
    pub async fn complete(&self, body: &str) -> Value {
        self.answer(CHAT, body).await
    }

    /// A streamed completion: the events of the whole stream.
    pub async fn stream(&self, body: &str) -> Vec<SseEvent> {
        sse_events(&self.stream_of(CHAT, body).await)
    }

    /// What a JSON body gets from an endpoint.
    pub async fn post_to(&self, path: &str, body: &str) -> (StatusCode, Value) {
        let (status, _, text) = call(&self.app, to(path, body)).await;
        (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}")))
    }

    /// An answer in one piece, to a request that must succeed.
    pub async fn answer(&self, path: &str, body: &str) -> Value {
        let (status, v) = self.post_to(path, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        v
    }

    /// The text of a whole stream.
    pub async fn stream_of(&self, path: &str, body: &str) -> String {
        let (status, headers, text) = call(&self.app, to(path, body)).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "text/event-stream; charset=utf-8"), "{headers:?}");
        text
    }

    /// What is wrong with a request: status, `error.code`, `error.param`.
    pub async fn refusal(&self, path: &str, body: &str) -> (u16, String, Option<String>) {
        let (status, v) = self.post_to(path, body).await;
        (status.as_u16(), error_code(&v), v["error"]["param"].as_str().map(str::to_owned))
    }

    pub async fn metrics(&self) -> String {
        call(&self.app, get("/metrics")).await.2
    }
}

pub async fn call(app: &axum::Router, req: Request<Body>) -> (StatusCode, Vec<(String, String)>, String) {
    let r = tokio::time::timeout(STUCK, app.clone().oneshot(req)).await.expect("nobody answers").unwrap();
    let status = r.status();
    let headers = r.headers().iter().map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string())).collect();
    let body = tokio::time::timeout(STUCK, r.into_body().collect()).await.expect("the answer does not end").unwrap();
    (status, headers, String::from_utf8(body.to_bytes().to_vec()).unwrap())
}

/// Sends a request for a stream and comes back once the stream is open. The task reads it to its end.
pub async fn open_stream(app: &axum::Router, req: Request<Body>) -> tokio::task::JoinHandle<String> {
    let r = tokio::time::timeout(STUCK, app.clone().oneshot(req)).await.expect("the stream does not open").unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    tokio::spawn(async move { String::from_utf8(r.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap() })
}

pub fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

pub const CHAT: &str = "/v1/chat/completions";

/// A request with these fields besides the model.
pub fn body(fields: Value) -> String {
    let mut body = serde_json::json!({"model": "spark"});
    body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    body.to_string()
}

pub fn chat(body: &str) -> Request<Body> {
    to(CHAT, body)
}

pub fn to(path: &str, body: &str) -> Request<Body> {
    Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

/// Raw HTTP over a real socket, for the tests that need a client that goes away.
pub async fn serve_rig(rig: &Rig) -> (std::net::SocketAddr, tokio::sync::oneshot::Sender<()>, tokio::task::JoinHandle<std::io::Result<()>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let (told, stops) = tokio::sync::oneshot::channel::<()>();
    let serving = sparkplug_server::serve(listener, rig.state.clone(), async move {
        let _ = rx.await;
        let _ = told.send(());
    });
    let server = tokio::spawn(async move {
        // Whoever waits for a server that does not end would wait for ever.
        let too_long = async {
            let _ = stops.await;
            tokio::time::sleep(STUCK).await;
        };
        tokio::select! {
            ended = serving => ended,
            () = too_long => panic!("the server has not ended in {STUCK:?}"),
        }
    });
    (addr, tx, server)
}

/// A chat request as it goes over the wire.
pub fn request(addr: std::net::SocketAddr, body: &str) -> String {
    format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
}

pub async fn send_chat(addr: std::net::SocketAddr, body: &str) -> tokio::net::TcpStream {
    use tokio::io::AsyncWriteExt;
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(request(addr, body).as_bytes()).await.unwrap();
    s
}

/// A client whose own buffers are small, so that what it leaves unread stays with the server.
pub async fn connect(addr: std::net::SocketAddr) -> tokio::net::TcpStream {
    let s = tokio::net::TcpSocket::new_v4().unwrap();
    s.set_recv_buffer_size(8 << 10).unwrap();
    s.connect(addr).await.unwrap()
}

pub const MS: Duration = Duration::from_millis(1);
/// Far more than anything over a socket here takes; what is not over by then is stuck.
pub const STUCK: Duration = Duration::from_secs(60);

pub async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let since = std::time::Instant::now();
    while !done() {
        assert!(since.elapsed() < STUCK, "waited {STUCK:?} until {what}");
        tokio::time::sleep(MS).await;
    }
}

/// Runs a test with clients that have to read in time. On a machine that is short of memory a process
/// stands still for seconds now and then; whoever was reading has then been silent for as long, and
/// the server is right to give them up. A test that fails in such a run has shown nothing: once more.
pub async fn unless_it_stood_still<T: std::future::Future<Output = ()> + Send + 'static>(test: impl Fn() -> T) {
    let begun = std::time::Instant::now();
    loop {
        let over = Arc::new(AtomicBool::new(false));
        let watch = std::thread::spawn({
            let over = over.clone();
            move || {
                let mut longest = Duration::ZERO;
                while !over.load(Ordering::Relaxed) {
                    let since = std::time::Instant::now();
                    std::thread::sleep(5 * MS);
                    longest = longest.max(since.elapsed());
                }
                longest
            }
        });
        let ended = tokio::spawn(test()).await;
        over.store(true, Ordering::Relaxed);
        let longest = watch.join().unwrap();
        match ended {
            Ok(()) => return,
            Err(e) if longest < 100 * MS || begun.elapsed() > STUCK => std::panic::resume_unwind(e.into_panic()),
            Err(_) => eprintln!("this process stood still for {longest:?}: once more"),
        }
    }
}

/// The `error.code` of an error body, after checking its shape (§6.9).
pub fn error_code(v: &Value) -> String {
    let e = &v["error"];
    assert!(e["message"].is_string() && e["type"].is_string() && e.get("param").is_some(), "{v}");
    assert_eq!(v.as_object().unwrap().len(), 1, "{v}");
    e["code"].as_str().unwrap().to_string()
}

/// One frame of an SSE body.
#[derive(Debug, Clone, PartialEq)]
pub enum SseEvent {
    Data(Value),
    Done,
    /// A comment line (`: keep-alive`).
    Comment(String),
}

/// Parses an SSE body, checking the framing: every frame is `data: <json>` or a comment, ends
/// with a blank line, and nothing is left over.
pub fn sse_events(body: &str) -> Vec<SseEvent> {
    assert!(body.is_empty() || body.ends_with("\n\n"), "the stream ends inside a frame: {body:?}");
    body.split_terminator("\n\n")
        .map(|frame| {
            assert!(!frame.contains('\n'), "one line per frame: {frame:?}");
            if let Some(comment) = frame.strip_prefix(':') {
                SseEvent::Comment(comment.trim().to_string())
            } else {
                match frame.strip_prefix("data: ").unwrap_or_else(|| panic!("not a data frame: {frame:?}")) {
                    "[DONE]" => SseEvent::Done,
                    json => SseEvent::Data(serde_json::from_str(json).unwrap_or_else(|e| panic!("not JSON ({e}): {json}"))),
                }
            }
        })
        .collect()
}

/// `completion_tokens_details` of an answer with so many tokens of reasoning, where nothing was predicted.
pub fn details(reasoning: usize) -> Value {
    json!({"reasoning_tokens": reasoning, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0})
}

/// The JSON events of a stream that ended properly with `[DONE]`.
pub fn chunks_of(events: &[SseEvent]) -> Vec<Value> {
    assert_eq!(events.last(), Some(&SseEvent::Done), "{events:?}");
    let data: Vec<Value> = events
        .iter()
        .filter_map(|e| match e {
            SseEvent::Data(v) => Some(v.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(events.iter().filter(|e| **e == SseEvent::Done).count(), 1);
    data
}

/// What a stream delivered, put back together as a client would.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Assembled {
    pub role: Option<String>,
    pub content: String,
    pub reasoning: String,
    /// `(id, name, arguments)` by index.
    pub tool_calls: Vec<(String, String, String)>,
    pub finish_reason: Option<String>,
    pub usage: Option<Value>,
}

/// The choices of a stream with several, each as [`assemble`] has it; the usage is the last one's.
pub fn assemble_choices(chunks: &[Value], n: usize) -> Vec<Assembled> {
    let of = |i: usize| {
        let own = chunks.iter().filter(|c| c.get("usage").is_some() && i + 1 == n || c["choices"][0]["index"] == i);
        let as_the_only_one = |mut c: Value| {
            if c.get("usage").is_none() {
                c["choices"][0]["index"] = 0.into();
            }
            c
        };
        assemble(&own.cloned().map(as_the_only_one).collect::<Vec<_>>())
    };
    assert!(chunks.iter().all(|c| c["choices"].as_array().unwrap().len() <= 1), "a chunk is about one choice");
    assert!(chunks.iter().filter_map(|c| c["choices"][0]["index"].as_u64()).all(|i| i < n as u64), "a choice nobody asked for");
    (0..n).map(of).collect()
}

pub fn assemble(chunks: &[Value]) -> Assembled {
    let mut a = Assembled::default();
    for c in chunks {
        if let Some(u) = c.get("usage") {
            assert_eq!(c["choices"].as_array().map(Vec::len), Some(0), "the usage chunk has no choices: {c}");
            a.usage = Some(u.clone());
            continue;
        }
        let choice = &c["choices"][0];
        assert_eq!(choice["index"], 0);
        let d = &choice["delta"];
        if let Some(r) = d.get("role") {
            a.role = Some(r.as_str().unwrap().to_string());
        }
        if let Some(t) = d.get("content").and_then(Value::as_str) {
            a.content.push_str(t);
        }
        if let Some(t) = d.get("reasoning").and_then(Value::as_str) {
            a.reasoning.push_str(t);
        }
        for call in d.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let i = call["index"].as_u64().unwrap() as usize;
            if let Some(id) = call.get("id") {
                assert_eq!(i, a.tool_calls.len(), "a call is announced once, in order: {c}");
                assert_eq!(call["type"], "function");
                a.tool_calls.push((id.as_str().unwrap().to_string(), call["function"]["name"].as_str().unwrap().to_string(), String::new()));
            }
            a.tool_calls[i].2.push_str(call["function"]["arguments"].as_str().unwrap());
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            assert!(a.finish_reason.is_none(), "one finish_reason per stream");
            assert_eq!(d.as_object().map(|o| o.len()), Some(0), "the last chunk has an empty delta: {c}");
            a.finish_reason = Some(f.to_string());
        }
    }
    a
}

/// The events of a stream of `/v1/responses`, whose framing is checked: the name of each is there twice, and
/// they are numbered.
pub fn response_events(stream: &str) -> Vec<Value> {
    assert!(stream.ends_with("\n\n"), "the stream ends inside a frame: {stream:?}");
    let mut events = vec![];
    for frame in stream.split_terminator("\n\n").filter(|frame| !frame.starts_with(':')) {
        let (name, data) = frame.split_once('\n').unwrap_or_else(|| panic!("a name and data: {frame:?}"));
        let data = data.strip_prefix("data: ").unwrap_or_else(|| panic!("no data: {frame:?}"));
        let event: Value = serde_json::from_str(data).unwrap_or_else(|e| panic!("not JSON ({e}): {data}"));
        assert_eq!((name.strip_prefix("event: "), event["sequence_number"].as_u64()), (event["type"].as_str(), Some(events.len() as u64)), "{frame}");
        events.push(event);
    }
    events
}

/// The items of a response as a client puts them together from the events between the first two and the last.
/// On the way it is checked that the items come one after the other, each with all of its events, and that
/// what is said at the end of each is what had come.
pub fn assembled_items(events: &[Value]) -> Vec<Value> {
    let (first, rest) = events.split_at(2);
    assert_eq!((&first[0]["type"], &first[1]["type"]), (&json!("response.created"), &json!("response.in_progress")));
    let (last, rest) = rest.split_last().unwrap();
    let mut items: Vec<Value> = vec![];
    let mut open = false;
    for e in rest {
        let kind = e["type"].as_str().unwrap();
        let at = e["output_index"].as_u64().unwrap() as usize;
        if kind == "response.output_item.added" {
            assert!(!open && at == items.len() && e["item"]["status"] == "in_progress", "{e}");
            items.push(e["item"].clone());
            open = true;
            continue;
        }
        assert!(open && at + 1 == items.len(), "about the item that is open: {e}");
        let item = &mut items[at];
        if kind == "response.output_item.done" {
            item["status"] = e["item"]["status"].clone();
            assert_eq!(e["item"], *item);
            open = false;
            continue;
        }
        assert_eq!((&e["item_id"], e.get("content_index").cloned()), (&item["id"], item.get("content").map(|_| json!(0))), "{e}");
        match kind {
            "response.content_part.added" => item["content"].as_array_mut().unwrap().push(e["part"].clone()),
            "response.output_text.delta" | "response.reasoning_text.delta" => {
                let part = &mut item["content"][0];
                assert_eq!(part["type"], kind.trim_start_matches("response.").trim_end_matches(".delta"));
                assert_ne!(e["delta"], "", "nothing is no news");
                part["text"] = json!(format!("{}{}", part["text"].as_str().unwrap(), e["delta"].as_str().unwrap()));
                if let Some(new) = e.get("logprobs") {
                    part["logprobs"].as_array_mut().unwrap().extend(new.as_array().unwrap().clone());
                }
            }
            "response.output_text.done" | "response.reasoning_text.done" => {
                let part = &mut item["content"][0];
                assert_eq!(e["text"], part["text"]);
                // Tokens that brought no text any more, those of a stop string, are here for the first time.
                if let Some(all) = e.get("logprobs") {
                    assert!(all.as_array().unwrap().starts_with(part["logprobs"].as_array().unwrap()), "{e}");
                    part["logprobs"] = all.clone();
                }
            }
            "response.content_part.done" => assert_eq!(e["part"], item["content"][0]),
            "response.function_call_arguments.delta" => {
                item["arguments"] = json!(format!("{}{}", item["arguments"].as_str().unwrap(), e["delta"].as_str().unwrap()));
            }
            "response.function_call_arguments.done" => assert_eq!((&e["arguments"], &e["name"]), (&item["arguments"], &item["name"])),
            _ => panic!("no such event: {e}"),
        }
    }
    assert!(!open || last["type"] == "response.failed", "every item ends");
    items
}

/// Starts all of these at once, and resolves when they are done.
pub fn together<T: Send + 'static>(tasks: impl IntoIterator<Item = impl Future<Output = T> + Send + 'static>) -> impl Future<Output = Vec<T>> {
    let running: Vec<_> = tasks.into_iter().map(tokio::spawn).collect();
    async move {
        let mut done = vec![];
        for task in running {
            done.push(task.await.unwrap());
        }
        done
    }
}

/// `fields` with more of them.
pub fn with(fields: &Value, more: Value) -> Value {
    let mut all = fields.clone();
    all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    all
}

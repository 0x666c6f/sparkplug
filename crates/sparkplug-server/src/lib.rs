//! sparkplug-server: the OpenAI-compatible HTTP surface of API_AND_CLI.md §6.
//!
//! - [`schema`]: the request of `POST /v1/chat/completions`, every field of §6.1 validated;
//! - [`template`]: Tekken v15 prompt rendering (§6.4), held to the T-TOK golden corpus, and the chat
//!   formats of the models that do not speak it;
//! - [`prompt`]: the server's use of it — default reasoning effort, where the answer starts;
//! - [`parser`]: the output parser over token ids (§6.5) — reasoning, content, tool calls;
//! - `response_format`: what holds an answer to a format, and the arguments of a strict tool to its parameters;
//! - [`stop`]: stop strings; [`chat`]: the non-streaming body and the SSE stream (§6.2, §6.3);
//! - `completions`: `/v1/completions`; `responses`: `/v1/responses`; `tokenize`: `/tokenize` and `/detokenize`;
//! - `messages`: `/v1/messages` and `/v1/messages/count_tokens`, for the clients of Anthropic's Messages API (§6.14);
//! - `outbox`, `conn`: a stream's way to its client, and the client's connection — how a client
//!   that left or stopped reading is noticed; `inbox`: the bodies of requests on their way in, and the
//!   memory they take; `places`: the engine's places when it is the server that ends an answer; `panics`:
//!   what a bug costs, and whom; `aside`: routes that a server which stops does not wait for;
//! - [`guard`]: a server that may not go on, an engine that hangs, and memory for the next request;
//!   [`selfcheck`]: an engine that computes the wrong tokens;
//! - [`errors`]: the error table (§6.9); [`metrics`]: `/metrics` (§6.8); `openapi`: `/openapi.json`;
//! - here: routing, bearer authentication, `/healthz` (alias `/health`), `/v1/models` and
//!   `/v1/models/{id}`.
//!
//! Every accepted socket gets `TCP_NODELAY` (on by default) so an SSE event leaves as soon as it
//! is written.
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::body::HttpBody;
use axum::extract::rejection::PathRejection;
use axum::extract::{Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use sparkplug_core::engine::{Engine, GenerateRequest, Generation};
use sparkplug_core::ids::TokenId;
use sparkplug_core::telemetry::TraceContext;
use sparkplug_core::{ChatDialect, Health, Rejected, Tokenizer};
use sparkplug_grammar::VocabMaskIndex;
use tokio::sync::Semaphore;

mod aside;
mod chat;
mod completions;
mod conn;
pub mod errors;
pub mod guard;
mod inbox;
pub mod json;
mod messages;
pub mod metrics;
mod no_reasoning;
mod openapi;
mod outbox;
mod panics;
pub mod parser;
mod pictures;
mod places;
pub mod prompt;
mod response_format;
mod responses;
pub mod schema;
pub mod selfcheck;
pub mod stop;
pub mod template;
mod tokenize;

// Use the same scripted HTTP fixture for unit tests that inspect private server state.
#[cfg(test)]
extern crate self as sparkplug_server;
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_rig;

pub use aside::Aside;
pub use conn::configure_socket;
pub use errors::ApiError;
pub use guard::{Guard, Memory};
pub use metrics::{Outcome, ServerMetrics};
pub use pictures::DEFAULT_PICTURE_BUDGET;
pub use prompt::{Renderer, Specials};
pub use schema::ReasoningEffort;
pub use selfcheck::{Checked, KnownAnswer};
pub use template::{ChatFormat, Grammar};

/// `--reasoning-field`: the name of the reasoning text in responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningField {
    #[default]
    Reasoning,
    ReasoningContent,
    Both,
}

impl ReasoningField {
    pub fn names(self) -> &'static [&'static str] {
        match self {
            ReasoningField::Reasoning => &["reasoning"],
            ReasoningField::ReasoningContent => &["reasoning_content"],
            ReasoningField::Both => &["reasoning", "reasoning_content"],
        }
    }
}

/// `--effort-none`: what `reasoning_effort: "none"` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EffortNone {
    /// The prompt names no effort. The model may reason all the same.
    #[default]
    Ask,
    /// The prompt also closes the reasoning before it begins, and the answer cannot have any.
    Hold,
}

/// `--stream-granularity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamGranularity {
    /// One chunk carries the text of one step (1 to 1 + K tokens).
    #[default]
    Step,
    /// One chunk per token.
    Token,
}

/// What the server says about the artifact it serves, and its request defaults.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Names accepted in `model` and listed by `/v1/models` (`--served-model-name`).
    pub served_model_names: Vec<String>,
    /// `--api-key`: if set, every endpoint but health and metrics needs `Authorization: Bearer KEY`.
    pub api_key: Option<String>,
    /// `--max-body-bytes`: the largest body of a request. All that are on their way in together take no more
    /// memory than five of these, and a little for each connection: the next one waits, unread.
    pub max_body_bytes: usize,
    /// `--parallel-encode`: let a lone large-body reader borrow one helper for a long text chat.
    pub parallel_encode: bool,
    /// Hex of the artifact UUID (`system_fingerprint`, `/v1/models`).
    pub artifact_uuid: String,
    /// The git revision the binary was built from (`build_info` on `/metrics`).
    pub git_sha: String,
    pub residency: String,
    /// The K of a request that names none (`/v1/models`), unless the engine picks it for every step
    /// (`ModelInfo::auto_k`).
    pub mtp_k: u8,
    /// `--ordered-choice-roles`: introduce the choices of a Chat stream in order.
    pub ordered_choice_roles: bool,
    /// `TCP_NODELAY` on every accepted connection (default on; `--no-tcp-nodelay` turns it off).
    pub tcp_nodelay: bool,
    /// `--max-concurrency` as configured (reported by `/healthz` and `/v1/models`).
    pub max_concurrency: u32,
    /// `--openai-effort-aliases`: translate extra OpenAI efforts before rendering Mistral prompts.
    pub openai_effort_aliases: bool,
    /// `--default-temperature`, `--default-top-p`, `--default-min-p`: applied when a request
    /// omits the field (the model card's values).
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_min_p: f32,
    /// `--default-reasoning-effort`; `None` renders no model settings for a request without one.
    pub default_reasoning_effort: Option<ReasoningEffort>,
    pub effort_none: EffortNone,
    pub reasoning_field: ReasoningField,
    pub stream_granularity: StreamGranularity,
    /// `--instruction-updates`: accept changes of instructions between turns in Mistral chats.
    pub instruction_updates: bool,
    /// `--strict-requests`: unknown request fields are errors.
    pub strict_requests: bool,
    /// `--fork-sub-agents`: a Messages sub-agent leaves a conversation that a hint keeps in its slot, and takes another.
    pub fork_sub_agents: bool,
    /// `--cache-grammars` reuses validated grammars by cache group. Enable only for trusted traffic.
    pub cache_grammars: bool,
    /// The interval of `: keep-alive` comments while a streamed request is queued or prefilling. Zero: none.
    pub keep_alive: Duration,
    /// `--client-timeout`: a client that takes nothing for this long while there is something for
    /// it, that stops for this long in the middle of a request, or that has vanished for this long,
    /// has given up its request. `None`: never. While bodies wait for memory, the one that they wait for
    /// has this long for all of its rest, and half a minute if this is `None`.
    pub client_timeout: Option<Duration>,
    /// How long a request may wait for a slot before it is refused after all. `None`, the default: until
    /// it gets one, or its client leaves. The queue is short, but each answer before it can take minutes.
    pub queue_timeout: Option<Duration>,
    /// The most a stream may hold for a client that reads more slowly than the model writes.
    pub max_stream_backlog_bytes: usize,
    /// `--vision-request-budget`: bytes of host memory for the pictures of all requests that wait or are being read. With
    /// an engine that has an image encoder.
    pub picture_budget: u64,
    /// The architecture's prompt dialect.
    pub dialect: ChatDialect,
    /// The chat format of a model that has one of its own; it counts instead of the dialect.
    pub format: Option<ChatFormat>,
    /// The model's end tokens (`eos_token_ids` of the artifact), when the engine knows only the first.
    /// Those the tokenizer has under a known name ([`prompt::END_TOKENS`]) need not be listed.
    pub end_tokens: Vec<TokenId>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            served_model_names: vec!["nemochonk-nano".into()],
            api_key: None,
            max_body_bytes: 32 << 20,
            parallel_encode: false,
            artifact_uuid: String::new(),
            git_sha: "unknown".into(),
            residency: "host".into(),
            mtp_k: 0,
            ordered_choice_roles: false,
            tcp_nodelay: true,
            max_concurrency: sparkplug_core::engine::DEFAULT_MAX_CONCURRENCY,
            openai_effort_aliases: false,
            default_temperature: 1.0,
            default_top_p: 1.0,
            default_min_p: 0.005,
            default_reasoning_effort: Some(ReasoningEffort::High),
            effort_none: EffortNone::Ask,
            reasoning_field: ReasoningField::Reasoning,
            stream_granularity: StreamGranularity::Step,
            instruction_updates: false,
            strict_requests: false,
            fork_sub_agents: false,
            cache_grammars: false,
            keep_alive: Duration::from_secs(15),
            client_timeout: Some(Duration::from_secs(30)),
            queue_timeout: None,
            max_stream_backlog_bytes: 8 << 20,
            picture_budget: DEFAULT_PICTURE_BUDGET,
            dialect: ChatDialect::MistralV15,
            format: None,
            end_tokens: vec![],
        }
    }
}

/// The smallest `max_body_bytes`: with less, a server would refuse requests of a line or two.
const SMALLEST_BODY_LIMIT: usize = 1 << 10;

impl ServerConfig {
    /// Refuses a configuration a server would start with and then answer every request with an error,
    /// or every request that leaves a field to its default. The message names the flag, and never says
    /// the API key.
    pub fn validate(&self) -> Result<(), String> {
        if self.served_model_names.is_empty() {
            return Err("--served-model-name: at least one name".into());
        }
        if let Some(name) = self.served_model_names.iter().find(|n| n.is_empty() || n.contains(char::is_whitespace)) {
            return Err(format!("--served-model-name {name:?}: a name is one word (several names are several values of the flag; its variable holds one)"));
        }
        match self.api_key.as_deref() {
            Some("") => return Err("--api-key: the key is empty, which no request can match; leave it out to serve without one".into()),
            // Header values are visible ASCII, and lose the spaces around them.
            Some(key) if key.trim() != key || !key.bytes().all(|b| (b' '..=b'~').contains(&b)) => {
                return Err("--api-key: no request can match a key with a space or a line end around it, or with characters other than visible ASCII".into())
            }
            _ => {}
        }
        for (flag, value, range) in [
            ("--default-temperature", self.default_temperature, &schema::TEMPERATURE),
            ("--default-top-p", self.default_top_p, &schema::TOP_P),
            ("--default-min-p", self.default_min_p, &schema::MIN_P),
        ] {
            if !(range.holds)(value.into()) {
                return Err(format!("{flag} {value}: must be a number {}", range.says));
            }
        }
        if self.max_body_bytes < SMALLEST_BODY_LIMIT {
            return Err(format!("--max-body-bytes {}: must be at least {SMALLEST_BODY_LIMIT}", self.max_body_bytes));
        }
        Ok(())
    }
}

/// Where answers get their tokens: the engine, or a scripted source in tests of the HTTP layer.
pub trait TokenSource: Send + Sync {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected>;

    /// [`TokenSource::submit`] of a request whose client says what the answer probably is
    /// (`prediction`, §6.1), as tokens. It is a hint for the drafter and never changes the answer, so
    /// a source may leave it.
    fn submit_predicted(&self, req: GenerateRequest, prediction: &[TokenId]) -> Result<Generation, Rejected> {
        let _ = prediction;
        self.submit(req)
    }

    /// Whether a generation that was cancelled still gets its last event, and gets it when its place is
    /// free for another. Then a client whose request the server has ended, and who comes back before the
    /// source has noticed, waits for that place instead of being refused. If not, a generation is dropped
    /// where it would be cancelled, and nobody waits for anything.
    fn ends_what_is_cancelled(&self) -> bool {
        false
    }
}

impl TokenSource for Engine {
    fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected> {
        Engine::submit(self, req)
    }

    fn submit_predicted(&self, req: GenerateRequest, prediction: &[TokenId]) -> Result<Generation, Rejected> {
        Engine::submit(self, GenerateRequest { prediction: prediction.to_vec(), ..req })
    }

    fn ends_what_is_cancelled(&self) -> bool {
        true
    }
}

struct Inner {
    /// `None`: the engine takes no pictures.
    pictures: Option<pictures::Pictures>,
    engine: Arc<Engine>,
    guard: Arc<Guard>,
    source: Arc<dyn TokenSource>,
    tokenizer: Arc<dyn Tokenizer>,
    specials: Specials,
    renderer: Renderer,
    cfg: ServerConfig,
    started: Instant,
    conn: Arc<ConnCounters>,
    metrics: ServerMetrics,
    inbox: inbox::Inbox,
    large_bodies: Arc<Semaphore>,
    places: places::Places,
    /// Made when it is first asked for ([`AppState::vocabulary`]).
    vocabulary: OnceLock<Arc<VocabMaskIndex>>,
    grammars: Option<response_format::Grammars>,
}

/// Large request bodies read at the same time. Each takes a core, which the engine's thread needs
/// too, and several times its size in memory. For as many of the largest there is room on their way in.
const LARGE_BODIES: usize = 4;

/// Accepted connections, and how many got `TCP_NODELAY`.
#[derive(Debug, Default)]
pub struct ConnCounters {
    pub accepted: AtomicU64,
    pub nodelay: AtomicU64,
}

/// Shared server state.
#[derive(Clone)]
pub struct AppState(Arc<Inner>);

impl AppState {
    /// The server over `engine`; `tokenizer` is the artifact's.
    pub fn new(engine: Arc<Engine>, tokenizer: Arc<dyn Tokenizer>, cfg: ServerConfig) -> AppState {
        AppState::guarded(Arc::new(Guard::new(engine)), tokenizer, cfg)
    }

    /// The server over the engine behind `guard`, which can ask for memory, and end the server.
    pub fn guarded(guard: Arc<Guard>, tokenizer: Arc<dyn Tokenizer>, cfg: ServerConfig) -> AppState {
        AppState::over(guard.clone(), guard, tokenizer, cfg)
    }

    /// As [`AppState::new`], with chat completions generated by `source` instead of the engine.
    pub fn with_source(engine: Arc<Engine>, source: Arc<dyn TokenSource>, tokenizer: Arc<dyn Tokenizer>, cfg: ServerConfig) -> AppState {
        AppState::over(Arc::new(Guard::new(engine)), source, tokenizer, cfg)
    }

    fn over(guard: Arc<Guard>, source: Arc<dyn TokenSource>, tokenizer: Arc<dyn Tokenizer>, cfg: ServerConfig) -> AppState {
        let engine = guard.engine().clone();
        let info = engine.info();
        let ends: Vec<TokenId> = std::iter::once(info.eos).chain(cfg.end_tokens.iter().copied()).collect();
        let specials = Specials::of(tokenizer.as_ref(), &ends);
        let empty_reasoning = cfg.effort_none == EffortNone::Hold && specials.think.is_some();
        let renderer = Renderer::new(tokenizer.as_ref(), cfg.dialect, info.bos, cfg.default_reasoning_effort)
            .with_format(cfg.format.clone())
            .with_empty_reasoning(empty_reasoning);
        let (started, conn, metrics) = (Instant::now(), Arc::default(), ServerMetrics::default());
        let (large_bodies, places) = (Arc::new(Semaphore::new(LARGE_BODIES)), places::Places::default());
        let inbox = inbox::Inbox::new(LARGE_BODIES, cfg.max_body_bytes, cfg.client_timeout);
        let vocabulary = OnceLock::new();
        let pictures = info.pictures.map(|spec| pictures::Pictures::new(spec, cfg.picture_budget, engine.config().max_new_pictures));
        AppState(Arc::new(Inner {
            pictures,
            engine,
            guard,
            source,
            tokenizer,
            specials,
            renderer,
            grammars: cfg.cache_grammars.then(Default::default),
            cfg,
            started,
            conn,
            metrics,
            inbox,
            large_bodies,
            places,
            vocabulary,
        }))
    }

    pub fn connections(&self) -> &ConnCounters {
        &self.0.conn
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.0.engine
    }

    /// What stands between the server and the engine.
    pub fn guard(&self) -> &Arc<Guard> {
        &self.0.guard
    }

    pub fn config(&self) -> &ServerConfig {
        &self.0.cfg
    }

    /// The counters of the HTTP layer.
    pub fn metrics(&self) -> &ServerMetrics {
        &self.0.metrics
    }

    pub fn tokenizer(&self) -> &Arc<dyn Tokenizer> {
        &self.0.tokenizer
    }

    pub fn specials(&self) -> &Specials {
        &self.0.specials
    }

    /// How prompts are laid out for the served model.
    pub fn renderer(&self) -> &Renderer {
        &self.0.renderer
    }

    /// The bytes that requests hold for their pictures now, and those they may. `None` without an image encoder.
    pub(crate) fn picture_bytes(&self) -> Option<(u64, u64)> {
        self.0.pictures.as_ref().map(pictures::Pictures::bytes)
    }

    /// What a request is held to.
    pub(crate) fn limits(&self) -> schema::Limits<'_> {
        let cfg = &self.0.cfg;
        let grammar = cfg.format.as_ref().map(|format| format.grammar);
        let (vocab_size, pictures) = (self.0.engine.info().vocab_size, self.0.pictures.as_ref());
        schema::Limits {
            served: &cfg.served_model_names,
            strict: cfg.strict_requests,
            openai_effort_aliases: cfg.openai_effort_aliases,
            vocab_size,
            grammar,
            pictures,
        }
    }

    /// The engine's part of a request: a prompt that leaves room for a token, and a budget cut to that room.
    pub(crate) fn generate(&self, prompt: Vec<TokenId>, budget: Option<u32>, logprobs: Option<u8>, common: &schema::Common) -> GenerateRequest {
        let remaining = self.0.engine.info().max_context - prompt.len() as u32;
        let mut generate = GenerateRequest::greedy(prompt, budget.map_or(remaining, |n| n.min(remaining)));
        generate.sampling = common.sampling(&self.0.cfg);
        if !common.ignore_eos {
            generate.stop_token_ids = self.0.specials.ends.iter().copied().collect();
        }
        (generate.k, generate.logprobs, generate.cache) = (common.mtp_k, logprobs, common.cache);
        (generate.ignore_eos, generate.stream, generate.retention) = (common.ignore_eos, common.stream, common.retention);
        generate
    }

    /// What structured output has to know of the tokens: the bytes of each.
    pub(crate) fn vocabulary(&self) -> &Arc<VocabMaskIndex> {
        let inner = &self.0;
        inner.vocabulary.get_or_init(|| Arc::new(response_format::index(inner.tokenizer.as_ref(), &inner.specials, inner.engine.info().vocab_size)))
    }

    pub(crate) fn inbox(&self) -> &inbox::Inbox {
        &self.0.inbox
    }

    pub(crate) fn large_bodies(&self) -> &Arc<Semaphore> {
        &self.0.large_bodies
    }

    pub(crate) fn places(&self) -> &places::Places {
        &self.0.places
    }

    /// Whether the engine would refuse a request now, and the server with it.
    pub(crate) fn is_full(&self) -> bool {
        let engine = &self.0.engine;
        let places = engine.config().max_concurrency as usize + engine.config().queue_capacity;
        self.0.places.none_left(|| {
            let st = engine.stats();
            (st.active + st.queued) as usize >= places
        })
    }

    /// Leave to ask the engine for a further choice of a request.
    pub(crate) fn further(&self) -> Option<places::Further> {
        let engine = &self.0.engine;
        self.0.places.further((engine.config().queue_capacity / 2).max(1), || {
            let st = engine.stats();
            st.active + st.queued < engine.config().max_concurrency
        })
    }

    /// Gives up a generation that is not over.
    pub(crate) fn give_up(&self, generation: Generation) {
        if self.0.source.ends_what_is_cancelled() {
            self.0.places.give_up(generation);
        }
    }

    pub(crate) fn source(&self) -> &dyn TokenSource {
        self.0.source.as_ref()
    }
}

tokio::task_local! {
    /// The span of its caller's trace that the request being answered belongs to.
    pub(crate) static CALLER: Option<TraceContext>;
}

/// Reads the `traceparent` header, for whichever handler answers the request.
async fn note_caller(req: Request, next: Next) -> Response {
    let caller = TraceContext::from_headers(req.headers().get_all("traceparent").iter().map(HeaderValue::as_bytes));
    CALLER.scope(caller, next.run(req)).await
}

/// The HTTP application.
pub fn router(state: AppState) -> Router {
    router_with(state, Router::new())
}

/// [`router`] with routes of the program that runs the server beside its own. They get what every route
/// has: the limit on the size of a body, an answer when a handler panics, and `Connection: close` once the
/// server shuts down. `--api-key` does not hold for them: they ask for a key themselves if they want one.
/// Panics if one of their paths is taken. A fallback of theirs is never asked. One that takes a body has to begin
/// its answer within [`ServerConfig::client_timeout`]: when all of the body is there only their handler knows.
pub fn router_with(state: AppState, extra: Router<AppState>) -> Router {
    let limit = state.0.cfg.max_body_bytes;
    let answers = Router::new()
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/responses", post(responses::responses))
        .route_layer(middleware::from_fn_with_state(state.clone(), guard::ask));
    let api = Router::new()
        .merge(answers)
        .route("/selfcheck", post(self_check))
        .route("/v1/models", get(models))
        // A name can have slashes in it, which a client may send as they are.
        .route("/v1/models/{*id}", get(model))
        .route("/tokenize", post(tokenize::tokenize))
        .route("/detokenize", post(tokenize::detokenize))
        .route("/openapi.json", openapi::route())
        // Before the layer, so that this answer too is for those who have the key.
        .method_not_allowed_fallback(method_not_allowed)
        .layer(middleware::from_fn(note_caller))
        .layer(middleware::from_fn_with_state(state.clone(), authenticate));
    Router::new()
        .route("/healthz", get(healthz))
        .route("/health", get(healthz))
        .route("/metrics", get(metrics_page))
        .method_not_allowed_fallback(method_not_allowed)
        .merge(api)
        .merge(messages::routes(&state))
        .merge(extra)
        .fallback(|| async { ApiError::not_found() })
        .layer(axum::extract::DefaultBodyLimit::max(limit))
        .layer(middleware::from_fn(own_up))
        .layer(middleware::from_fn_with_state(state.clone(), say_goodbye))
        .with_state(state)
}

/// Serves `router(state)` on `listener` until `shutdown` resolves, then closes the listener and ends
/// once the open connections have: those without a request at once, the others with its answer. A client
/// that is in the middle of sending one has a second for the rest. Accepted sockets get the options of
/// [`configure_socket`] (`TCP_NODELAY` by default, and the client timeout).
///
/// To stop without leaving anybody without an answer, drain the engine first ([`Engine::drain`]) and
/// resolve `shutdown` when that is done: a draining server tells new requests 503 `shutting_down` and
/// `/healthz` `draining`, a closed one can tell them nothing.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: AppState,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    serve_with(listener, state, Router::new(), shutdown).await
}

/// [`serve`] for [`router_with`]. A response of one of the `extra` routes that has no end of its own holds up
/// the shutdown until it is broken off: it has to end by itself once the engine drains, or be one of an [`Aside`].
pub async fn serve_with(
    listener: tokio::net::TcpListener,
    state: AppState,
    extra: Router<AppState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    response_format::prepare(&state);
    let closing = Arc::new(OnceLock::new());
    let listener = conn::Accept { listener, cfg: state.0.cfg.clone(), counters: state.0.conn.clone(), closing: closing.clone() };
    let shutdown = async move {
        shutdown.await;
        let _ = closing.set(tokio::time::Instant::now());
    };
    let app = router_with(state, extra);
    axum::serve(listener, app.into_make_service_with_connect_info::<conn::Conn>()).with_graceful_shutdown(shutdown).await
}

/// A server that is shutting down answers, and says that the connection ends with that: what a client
/// asks next goes over a new one, to whichever server a balancer picks, and not into a socket that is
/// closed under it. So does any server where the body of the request is in the way of the next one.
async fn say_goodbye(State(s): State<AppState>, req: Request, next: Next) -> Response {
    let conn = conn::of(&req);
    if let Some(conn) = &conn {
        conn.begun(req.body().is_end_stream());
    }
    let mut answer = next.run(req).await;
    if let Some(conn) = &conn {
        conn.answered().await;
    }
    if matches!(s.0.guard.health(), Health::Draining | Health::Stopped | Health::Failed) {
        answer.headers_mut().insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    answer
}

/// Answers a request whose handler panicked. The task of a stream sees to that itself.
async fn own_up(req: Request, next: Next) -> Response {
    panics::caught(next.run(req)).await.unwrap_or_else(IntoResponse::into_response)
}

async fn authenticate(State(s): State<AppState>, headers: HeaderMap, req: Request, next: Next) -> Response {
    if let Some(key) = &s.0.cfg.api_key {
        if !bearer(&headers).is_some_and(|token| constant_time_eq(token.as_bytes(), key.as_bytes())) {
            return ApiError::invalid_api_key().into_response();
        }
    }
    next.run(req).await
}

/// The token of `Authorization: Bearer TOKEN`. The name of the scheme may be written in any case
/// (RFC 9110 §11.1); the token is taken as it stands.
fn bearer(headers: &HeaderMap) -> Option<&str> {
    let (scheme, token) = headers.get(header::AUTHORIZATION)?.to_str().ok()?.split_once(' ')?;
    scheme.eq_ignore_ascii_case("Bearer").then_some(token)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn healthz(State(s): State<AppState>) -> Response {
    use axum::http::StatusCode;
    let e = &s.0.engine;
    let st = e.stats();
    let (code, body) = match s.0.guard.health() {
        Health::Starting => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "starting"})),
        h @ (Health::Ready | Health::Busy) => (
            StatusCode::OK,
            json!({"status": "ready", "state": format!("{h:?}"), "queue_depth": st.queued, "active": st.active,
                   "max_concurrency": s.0.cfg.max_concurrency, "uptime_s": s.0.started.elapsed().as_secs_f64()}),
        ),
        Health::Draining | Health::Stopped => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "draining"})),
        Health::Failed => (StatusCode::SERVICE_UNAVAILABLE, json!({"status": "failed", "error": errors::ENGINE_FAILED})),
    };
    (code, axum::Json(body)).into_response()
}

/// One of the served names. They all stand for the one model there is.
fn model_json(s: &AppState, name: &str) -> Value {
    let (info, cfg) = (s.0.engine.info(), &s.0.cfg);
    json!({
        "id": name, "object": "model", "created": chat::unix_now(), "owned_by": "sparkplug",
        "max_model_len": info.max_context,
        "x_sparkplug": {"arch": info.arch.name(), "recipe": info.recipe.name(), "artifact_uuid": cfg.artifact_uuid,
                        "mtp_k": if info.auto_k { json!("auto") } else { json!(cfg.mtp_k) }, "residency": cfg.residency, "max_concurrency": cfg.max_concurrency,
                        "runtime_profile": info.runtime_profile.resolved.name(),
                        "runtime_profile_requested": info.runtime_profile.requested.name()}
    })
}

async fn models(State(s): State<AppState>) -> axum::Json<Value> {
    let data: Vec<Value> = s.0.cfg.served_model_names.iter().map(|name| model_json(&s, name)).collect();
    axum::Json(json!({"object": "list", "data": data}))
}

/// `GET /v1/models/{id}`: the entry of one name.
async fn model(State(s): State<AppState>, id: Result<Path<String>, PathRejection>) -> Response {
    // Bytes that are no text are nobody's name.
    let Ok(Path(id)) = id else { return ApiError::not_found().into_response() };
    let served = &s.0.cfg.served_model_names;
    if served.contains(&id) {
        axum::Json(model_json(&s, &id)).into_response()
    } else {
        ApiError::model_not_found(&id, served).into_response()
    }
}

/// `POST /selfcheck`: asks the engine for the answers that are known, and waits for them.
async fn self_check(State(s): State<AppState>, req: Request) -> Response {
    // Whatever body it has is ignored, also if it is still to come. The answer may take longer than a client may be
    // silent before that.
    let conn = conn::of(&req);
    if let Some(conn) = &conn {
        conn.waive();
    }
    let guard = s.guard();
    let answer = async {
        if guard.known_answers() == 0 {
            return Err(ApiError::no_self_check());
        }
        // The conversations in the slots are being saved, and a check would take slots from them. Whoever shuts the
        // server down has it checked once more after that.
        if guard.health() == Health::Draining {
            return Err(ApiError::shutting_down());
        }
        match guard.self_check(1).await {
            Checked::Passed { prompts, tokens, took } => {
                Ok(axum::Json(json!({"status": "passed", "prompts": prompts, "tokens": tokens, "seconds": took.as_secs_f64()})).into_response())
            }
            Checked::Wrong(how) => Err(ApiError::self_check_failed(how)),
            Checked::NotRun => Err(match guard.health() {
                Health::Failed => ApiError::engine_failed(),
                _ => ApiError::shutting_down(),
            }),
        }
    };
    // Others wait for this check to end: it is not made for a client that has left.
    chat::unless_left(conn.as_ref(), answer).await
}

async fn method_not_allowed(method: Method, uri: Uri) -> ApiError {
    ApiError::method_not_allowed(method.as_str(), uri.path())
}

async fn metrics_page(State(s): State<AppState>) -> Response {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], metrics::render(&s)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configuration_that_would_refuse_every_request_is_refused_itself() {
        type Change = fn(&mut ServerConfig);
        let with = |change: Change| {
            let mut cfg = ServerConfig::default();
            change(&mut cfg);
            cfg.validate()
        };
        let good: [Change; 9] = [
            |_| {},
            |c| c.api_key = Some("s3cret".into()),
            |c| c.api_key = Some("two words ~!".into()),
            |c| c.served_model_names = vec!["spark".into(), "org/nemochonk-nano:latest".into()],
            |c| c.default_temperature = 0.0,
            |c| c.default_temperature = 2.0,
            |c| c.default_top_p = 1e-6,
            |c| c.default_min_p = 0.0,
            |c| c.max_body_bytes = 1024,
        ];
        for (i, change) in good.into_iter().enumerate() {
            assert_eq!(with(change), Ok(()), "{i}");
        }
        let bad: [(&str, Change); 22] = [
            ("--api-key", |c| c.api_key = Some("".into())),
            ("--api-key", |c| c.api_key = Some("s3cret ".into())),
            ("--api-key", |c| c.api_key = Some(" s3cret".into())),
            ("--api-key", |c| c.api_key = Some("s3cret\r".into())),
            ("--api-key", |c| c.api_key = Some("s3\ncret".into())),
            ("--api-key", |c| c.api_key = Some("s3cr\u{e9}t".into())),
            ("--served-model-name", |c| c.served_model_names = vec![]),
            ("--served-model-name", |c| c.served_model_names = vec!["".into()]),
            ("--served-model-name", |c| c.served_model_names = vec!["spark".into(), "nemochonk-nano ".into()]),
            ("--served-model-name", |c| c.served_model_names = vec!["nemochonk-nano spark".into()]),
            ("--default-temperature", |c| c.default_temperature = 5.0),
            ("--default-temperature", |c| c.default_temperature = -0.1),
            ("--default-temperature", |c| c.default_temperature = f32::NAN),
            ("--default-temperature", |c| c.default_temperature = f32::INFINITY),
            ("--default-top-p", |c| c.default_top_p = 7.0),
            ("--default-top-p", |c| c.default_top_p = 0.0),
            ("--default-top-p", |c| c.default_top_p = f32::NAN),
            ("--default-min-p", |c| c.default_min_p = 1.0),
            ("--default-min-p", |c| c.default_min_p = -0.005),
            ("--default-min-p", |c| c.default_min_p = f32::NAN),
            ("--max-body-bytes", |c| c.max_body_bytes = 0),
            ("--max-body-bytes", |c| c.max_body_bytes = 32),
        ];
        for (i, (flag, change)) in bad.into_iter().enumerate() {
            let why = with(change).expect_err(&format!("{flag} {i} is accepted"));
            assert!(why.starts_with(flag), "{why}");
            assert!(!why.contains("cr"), "the key is shown: {why}");
        }
    }
}

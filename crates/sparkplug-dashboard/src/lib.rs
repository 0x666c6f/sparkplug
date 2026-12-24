//! sparkplug-dashboard: a page that shows a running sparkplug server at a glance, and the routes behind it.
//!
//! - [`router`]: the page under `/dashboard`, its numbers under `/v1/telemetry`, `/readyz`, and `/debug` for
//!   whoever looks closer. No route changes anything, and no answer holds a prompt, an output or a token id
//!   unless the source puts one into its JSON;
//! - [`Source`]: where the numbers come from, as finished JSON. This crate passes it on, and reads four things in
//!   it: a frame's number, whether the engine is over, the commit for the name of a bundle, and where the time goes;
//! - `access`: who may see what, and from where; `stream`: the events of `/v1/telemetry/stream`; `bottlenecks`: what keeps the
//!   server from being faster, worked out from its snapshot; `assets`: the files of the page, compiled in;
//!   `errors`: errors in the form of the server's other routes.
use std::fmt::{self, Write as _};
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::{PathRejection, QueryRejection};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderName, Method, StatusCode, Uri};
use axum::middleware;
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use axum::Router;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::{broadcast, watch, OwnedSemaphorePermit, Semaphore};

mod access;
mod assets;
mod bottlenecks;
mod errors;
mod stream;

use errors::ApiError;

/// Where the page gets its numbers: finished JSON in the schema of `/v1/telemetry` (`sparkplug-live`), or a
/// scripted source in tests. Only [`Source::subscribe`] is called on a thread that serves other connections too,
/// and has to answer at once. What the others are asked, they are asked one at a time on a thread for work that
/// takes time, so all viewers together keep no more than one CPU busy with it.
pub trait Source: Send + Sync + 'static {
    /// The `Snapshot`: everything there is to know now.
    fn snapshot(&self) -> Arc<str>;
    /// What changes from now on.
    fn subscribe(&self) -> Subscription;
    /// The columns of past values.
    fn history(&self, res: Resolution) -> Arc<str>;
    /// How often each expert was used; `None` if nobody counts.
    fn experts(&self, q: ExpertQuery) -> Option<Arc<str>>;
    /// A page of `/debug`; `None` if there is no such request.
    fn debug(&self, what: DebugPage) -> Option<String>;
    fn ready(&self) -> Readiness;
    /// The diagnostic bundle, a `.tar.gz`. Called on the runtime, and dropped if whoever asked for it leaves.
    fn bundle(&self) -> Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send>>;
}

/// One viewer's connection to a [`Source`].
pub struct Subscription {
    /// The latest `Frame`. Whoever publishes one does not wait for its viewers.
    pub frames: watch::Receiver<Arc<str>>,
    /// Everything a viewer must not miss: one that falls behind gets a new snapshot instead.
    pub events: broadcast::Receiver<Event>,
    /// Dropped with the connection.
    pub guard: Box<dyn Send>,
}

/// An event of the stream besides `frame`: `series`, `anomaly`, `done`, or `bye`, which is the last. One called
/// `hello` has no data: the viewer begins again with a new snapshot, as if it had fallen behind.
#[derive(Debug, Clone)]
pub struct Event {
    pub name: &'static str,
    pub data: Arc<str>,
}

impl Event {
    /// For [`Subscription::events`], from a source that has a type of its own for its events, as `sparkplug-live`
    /// does. A task passes them on until the viewer is gone, so call it where [`Source::subscribe`] is called: on
    /// the runtime.
    pub fn passed_on<E: Clone + Send + 'static>(mut from: broadcast::Receiver<E>, event: fn(E) -> Event) -> broadcast::Receiver<Event> {
        let (to, events) = broadcast::channel(256);
        tokio::spawn(async move {
            loop {
                let next = tokio::select! {
                    next = from.recv() => next,
                    () = to.closed() => return,
                };
                let next = match next {
                    Ok(theirs) => event(theirs),
                    Err(RecvError::Lagged(_)) => {
                        // What is still in their ring is older than the snapshot that the viewer gets now.
                        from = from.resubscribe();
                        Event { name: "hello", data: "".into() }
                    }
                    Err(RecvError::Closed) => return,
                };
                let _ = to.send(next);
            }
        });
        events
    }
}

/// How far apart the values of a history are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// Ten minutes, by the second.
    Second,
    /// A day, by the minute.
    Minute,
}

/// Which counts of the experts are asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertQuery {
    /// Those of prefill passes instead of decode steps.
    pub prefill: bool,
    /// Those of the last seconds; `None`: since the start.
    pub window_s: Option<u32>,
}

/// The pages of `/debug`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugPage {
    Requests,
    Request(u64),
    Memory,
    Config,
    Anomalies,
}

/// The answer of `/readyz`: whether a request sent now can be served, and if not, why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Readiness {
    pub ready: bool,
    pub reasons: Vec<String>,
    pub queued: u32,
    pub active: u32,
}

/// Who may look, and how many at a time.
#[derive(Clone)]
pub struct Access {
    /// `--api-key`: all data needs it. Without one, a request has to name an IP address or this machine itself.
    pub key: Option<String>,
    /// The most streams at a time. One whose viewer has stopped reading counts until its connection is closed, which is
    /// up to the server that these routes are part of: `sparkplug-server` does it after `--client-timeout`.
    pub viewers: usize,
    /// Whether other machines may ask. If not, a request needs a `ConnectInfo<SocketAddr>` among its extensions with an
    /// address of this machine's own, 127.0.0.1 for one, and no header by which a proxy says that it passes it on.
    pub other_machines: bool,
}

impl Default for Access {
    fn default() -> Self {
        Access { key: None, viewers: 8, other_machines: false }
    }
}

impl fmt::Debug for Access {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Access")
            .field("key", &self.key.as_ref().map(|_| "set"))
            .field("viewers", &self.viewers)
            .field("other_machines", &self.other_machines)
            .finish()
    }
}

/// What the stream counts.
#[derive(Debug, Default)]
pub struct Counters {
    viewers: AtomicU64,
    frames_skipped: AtomicU64,
}

impl Counters {
    /// Streams that are open now.
    pub fn viewers(&self) -> u64 {
        self.viewers.load(Relaxed)
    }

    /// Frames that a viewer who wanted every one did not get, because it had not taken the one before.
    pub fn frames_skipped(&self) -> u64 {
        self.frames_skipped.load(Relaxed)
    }

    /// Writes them to a page of `/metrics`: `sparkplug_dashboard_*`.
    pub fn render_prometheus(&self, out: &mut String) {
        for (name, kind, help, value) in [
            ("viewers", "gauge", "Open streams of the dashboard.", self.viewers()),
            ("frames_skipped_total", "counter", "Frames a viewer of the dashboard was too slow for.", self.frames_skipped()),
        ] {
            let _ = writeln!(out, "# HELP sparkplug_dashboard_{name} {help}\n# TYPE sparkplug_dashboard_{name} {kind}\nsparkplug_dashboard_{name} {value}");
        }
    }
}

/// The most answers besides the streams that are on their way at a time. Each holds its page until the kernel has all of
/// it, so whoever asks for one after the other and reads none would fill the memory.
const ANSWERS: usize = 32;

struct Inner {
    src: Arc<dyn Source>,
    access: Access,
    counters: Arc<Counters>,
    /// The places for viewers.
    places: Arc<Semaphore>,
    /// Held while the source is asked something.
    asking: Arc<Semaphore>,
    /// The places for [`ANSWERS`].
    answers: Arc<Semaphore>,
    /// Held while a bundle is made, and until it is gone.
    bundling: Arc<Semaphore>,
}

impl Inner {
    /// Asks the source on another thread, once those who came before have their answer. The threads that serve the
    /// connections, those of the API too, go on meanwhile.
    async fn ask<T: Send + 'static>(&self, question: impl FnOnce(&dyn Source) -> T + Send + 'static) -> T {
        let turn = self.asking.clone().acquire_owned().await.expect("nobody closes it");
        let src = self.src.clone();
        let asked = tokio::task::spawn_blocking(move || {
            let _turn = turn;
            question(&*src)
        });
        match asked.await {
            Ok(answer) => answer,
            // For whoever deals with the panics of all handlers.
            Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
            // The runtime is being shut down, and this with it.
            Err(_) => std::future::pending().await,
        }
    }

    fn place(&self) -> Result<Place, ApiError> {
        self.answers.clone().try_acquire_owned().map(Place).map_err(|_| ApiError::too_many_answers(ANSWERS))
    }
}

/// One of the [`ANSWERS`].
struct Place(#[allow(dead_code)] OwnedSemaphorePermit);

impl Place {
    /// An answer that has this place until the last of it is written, or its connection closed.
    fn json(self, body: impl AsRef<[u8]> + Send + 'static) -> Response {
        json(StatusCode::OK, held(body, self))
    }

    fn shared(self, body: Arc<str>) -> Response {
        self.json(Arc::<[u8]>::from(body))
    }
}

/// Bytes that keep something else for as long as they are there.
fn held(bytes: impl AsRef<[u8]> + Send + 'static, with: impl Send + 'static) -> Bytes {
    struct Held<B, W>(B, #[allow(dead_code)] W);
    impl<B: AsRef<[u8]>, W> AsRef<[u8]> for Held<B, W> {
        fn as_ref(&self) -> &[u8] {
            self.0.as_ref()
        }
    }
    Bytes::from_owner(Held(bytes, with))
}

#[derive(Clone)]
struct App(Arc<Inner>);

/// The page and its routes, to be merged into the server's own. They bring their own check of the key and no
/// fallback, so they fit beside any other route.
pub fn router<S: Clone + Send + Sync + 'static>(src: Arc<dyn Source>, access: Access) -> Router<S> {
    router_counted(src, access, Arc::default())
}

/// [`router`] with counters that the caller can show on `/metrics`.
pub fn router_counted<S: Clone + Send + Sync + 'static>(src: Arc<dyn Source>, access: Access, counters: Arc<Counters>) -> Router<S> {
    let places = Arc::new(Semaphore::new(access.viewers.min(Semaphore::MAX_PERMITS)));
    let [asking, bundling, answers] = [1, 1, ANSWERS].map(|n| Arc::new(Semaphore::new(n)));
    let app = App(Arc::new(Inner { src, access, counters, places, asking, answers, bundling }));
    let page = Router::new()
        .route("/dashboard", get(assets::page))
        // At this address the page would look for its files in the wrong place.
        .route("/dashboard/", get(|| async { Redirect::temporary("../dashboard") }))
        .route("/dashboard/app.js", get(assets::app))
        .route("/dashboard/charts.js", get(assets::charts))
        .route("/dashboard/app.css", get(assets::style))
        .method_not_allowed_fallback(method_not_allowed);
    let data = Router::new()
        .route("/v1/telemetry/snapshot", get(snapshot))
        .route("/v1/telemetry/stream", get(watch_stream))
        .route("/v1/telemetry/history", get(history))
        .route("/v1/telemetry/experts", get(experts))
        .route("/v1/telemetry/bottlenecks", get(bottlenecks))
        .route("/debug/requests", get(requests))
        .route("/debug/requests/{id}", get(request))
        .route("/debug/memory", get(memory))
        .route("/debug/config", get(config))
        .route("/debug/anomalies", get(anomalies))
        .route("/debug/bundle", get(bundle))
        // Before the layer, so that this answer too is for those who have the key.
        .method_not_allowed_fallback(method_not_allowed)
        .layer(middleware::from_fn_with_state(app.clone(), access::authenticate));
    // Asked by balancers and supervisors under whatever name they know the machine by, as `/healthz` is.
    let probe = Router::new().route("/readyz", get(readyz)).method_not_allowed_fallback(method_not_allowed);
    page.merge(data)
        .layer(middleware::from_fn_with_state(app.clone(), access::keep_out_other_sites))
        .layer(middleware::from_fn_with_state(app.clone(), access::keep_out_other_machines))
        .merge(probe)
        .layer(middleware::map_response(access::confine))
        .with_state(app)
}

/// An answer in JSON. Nobody may keep a copy: the next one is different.
fn json(status: StatusCode, body: impl Into<Bytes>) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "no-store")], body.into()).into_response()
}

async fn snapshot(State(App(d)): State<App>) -> Result<Response, ApiError> {
    let place = d.place()?;
    Ok(place.shared(d.ask(|src| src.snapshot()).await))
}

/// The parameters of a query, as text: what is wrong with one is said in the words of the API.
#[derive(Deserialize)]
struct Asked {
    hz: Option<String>,
    res: Option<String>,
    phase: Option<String>,
    window: Option<String>,
}

type Parameters = Result<Query<Asked>, QueryRejection>;

fn asked(q: Parameters) -> Result<Asked, ApiError> {
    q.map(|Query(q)| q).map_err(|_| ApiError::invalid_value(None, "the query cannot be read; a parameter may be given once"))
}

async fn watch_stream(State(App(d)): State<App>, q: Parameters) -> Result<Response, ApiError> {
    let hz = match asked(q)?.hz.as_deref() {
        None => stream::FASTEST,
        Some(hz) => {
            hz.parse().ok().filter(|hz| (1..=stream::FASTEST).contains(hz)).ok_or_else(|| ApiError::invalid_value(Some("hz"), "must be 1, 2, 3 or 4"))?
        }
    };
    stream::open(&d, hz)
}

async fn history(State(App(d)): State<App>, q: Parameters) -> Result<Response, ApiError> {
    let res = match asked(q)?.res.as_deref() {
        None | Some("1s") => Resolution::Second,
        Some("1m") => Resolution::Minute,
        Some(_) => return Err(ApiError::invalid_value(Some("res"), "must be 1s (ten minutes, by the second) or 1m (a day, by the minute)")),
    };
    let place = d.place()?;
    Ok(place.shared(d.ask(move |src| src.history(res)).await))
}

async fn experts(State(App(d)): State<App>, q: Parameters) -> Result<Response, ApiError> {
    let q = asked(q)?;
    let prefill = match q.phase.as_deref() {
        None | Some("decode") => false,
        Some("prefill") => true,
        Some(_) => return Err(ApiError::invalid_value(Some("phase"), "must be decode or prefill")),
    };
    let window_s = match q.window.as_deref() {
        None => None,
        Some(window) => {
            let seconds = window.strip_suffix('s').and_then(|s| s.parse().ok()).filter(|&s: &u32| s > 0);
            Some(
                seconds
                    .ok_or_else(|| ApiError::invalid_value(Some("window"), "must be a number of seconds, such as 60s; leave it out for all since the start"))?,
            )
        }
    };
    let place = d.place()?;
    let counts = d.ask(move |src| src.experts(ExpertQuery { prefill, window_s })).await;
    counts
        .map(|counts| place.shared(counts))
        .ok_or_else(|| ApiError::not_found("this server does not count how often each expert is used, or its model has none"))
}

async fn bottlenecks(State(App(d)): State<App>) -> Result<Response, ApiError> {
    let place = d.place()?;
    let found = d.ask(|src| bottlenecks::find(&src.snapshot()).map(|found| serde_json::to_vec(&found).expect("strings and numbers")));
    let found = found.await.map_err(|e| {
        tracing::warn!("the snapshot is not in the schema that the dashboard knows: {e}");
        ApiError::internal("the server's own numbers cannot be read; its log says why")
    })?;
    Ok(place.json(found))
}

async fn readyz(State(App(d)): State<App>) -> Response {
    let r = d.ask(|src| src.ready()).await;
    let status = if r.ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    json(status, serde_json::to_vec(&r).expect("strings and numbers"))
}

async fn debug_page(d: &Inner, what: DebugPage) -> Result<Response, ApiError> {
    let place = d.place()?;
    let page = d.ask(move |src| src.debug(what)).await;
    page.map(|body| place.json(body)).ok_or_else(|| match what {
        DebugPage::Request(id) => ApiError::not_found(format!("no request {id}: it never was, or it ended before the last 256")),
        _ => ApiError::not_found("the server does not have this page"),
    })
}

async fn requests(State(App(d)): State<App>) -> Result<Response, ApiError> {
    debug_page(&d, DebugPage::Requests).await
}

async fn request(State(App(d)): State<App>, id: Result<Path<u64>, PathRejection>) -> Result<Response, ApiError> {
    let Ok(Path(id)) = id else { return Err(ApiError::not_found("a request has a number")) };
    debug_page(&d, DebugPage::Request(id)).await
}

async fn memory(State(App(d)): State<App>) -> Result<Response, ApiError> {
    debug_page(&d, DebugPage::Memory).await
}

async fn config(State(App(d)): State<App>) -> Result<Response, ApiError> {
    debug_page(&d, DebugPage::Config).await
}

async fn anomalies(State(App(d)): State<App>) -> Result<Response, ApiError> {
    debug_page(&d, DebugPage::Anomalies).await
}

/// The diagnostic bundle. There is one at a time: it reads the whole ring, and is the largest answer of all.
async fn bundle(State(App(d)): State<App>) -> Result<Response, ApiError> {
    let Ok(one) = d.bundling.clone().try_acquire_owned() else { return Err(ApiError::bundle_in_progress()) };
    let bytes = d.src.bundle().await.map_err(|e| {
        tracing::warn!("the diagnostic bundle could not be made: {e}");
        ApiError::internal("the bundle could not be made; the server's log says why")
    })?;
    let name = d.ask(|src| bundle_name(SystemTime::now(), &src.snapshot())).await;
    let name = format!("attachment; filename=\"{name}\"");
    let headers = [(header::CONTENT_TYPE, "application/gzip"), (header::CACHE_CONTROL, "no-store"), (header::CONTENT_DISPOSITION, name.as_str())];
    Ok((headers, held(bytes, one)).into_response())
}

/// `sparkplug-bundle-<utc>-<commit>.tar.gz`.
fn bundle_name(now: SystemTime, snapshot: &str) -> String {
    #[derive(Deserialize)]
    struct Snapshot {
        build: Build,
    }
    #[derive(Deserialize)]
    struct Build {
        git_sha: String,
    }
    let sha = serde_json::from_str::<Snapshot>(snapshot).map(|s| s.build.git_sha).unwrap_or_default();
    // It goes into a header and becomes the name of a file.
    let mut commit: String = sha.chars().filter(char::is_ascii_alphanumeric).take(12).collect();
    if commit.is_empty() {
        commit = "unknown".into();
    }
    format!("sparkplug-bundle-{}-{commit}.tar.gz", utc(now.duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO).as_secs()))
}

/// A time as `20261222T095600Z`.
fn utc(unix_s: u64) -> String {
    let (days, s) = (unix_s / 86_400, unix_s % 86_400);
    // Years that begin in March end with the day that leap years add. An era is 400 of them.
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = era * 400 + yoe + u64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z", s / 3_600, s / 60 % 60, s % 60)
}

async fn method_not_allowed(method: Method, uri: Uri) -> ApiError {
    ApiError::method_not_allowed(method.as_str(), uri.path())
}

/// A header by a name that `http` has no constant for.
const fn header_name(name: &'static str) -> HeaderName {
    HeaderName::from_static(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_written_as_the_calendar_has_it() {
        for (unix_s, text) in [
            (0, "19700101T000000Z"),
            (951_782_400, "20000229T000000Z"),
            (951_868_800, "20000301T000000Z"),
            (1_709_251_199, "20240229T235959Z"),
            (1_735_689_599, "20241231T235959Z"),
            (1_797_926_400, "20261222T080000Z"),
            (4_107_542_400, "21000301T000000Z"),
        ] {
            assert_eq!(utc(unix_s), text);
        }
    }

    #[test]
    fn a_bundle_is_named_after_its_time_and_the_commit() {
        let at = UNIX_EPOCH + Duration::from_secs(1_797_926_400);
        let name = |snapshot: &str| bundle_name(at, snapshot);
        assert_eq!(name(r#"{"build": {"git_sha": "6d795e7", "version": "0.1.0"}}"#), "sparkplug-bundle-20261222T080000Z-6d795e7.tar.gz");
        assert_eq!(name(r#"{"build": {"git_sha": "6d795e7c0b1d2e3f4a5b6c7d8e9f"}}"#), "sparkplug-bundle-20261222T080000Z-6d795e7c0b1d.tar.gz");
        // Nothing that ends the header, or the name in it.
        assert_eq!(name(r#"{"build": {"git_sha": "a\"\r\n../é"}}"#), "sparkplug-bundle-20261222T080000Z-a.tar.gz");
        for unknown in ["", "{}", r#"{"build": {"git_sha": ""}}"#] {
            assert_eq!(name(unknown), "sparkplug-bundle-20261222T080000Z-unknown.tar.gz");
        }
    }

    #[test]
    fn the_key_is_not_in_the_debug_output() {
        let access = Access { key: Some("s3cret".into()), ..Access::default() };
        assert_eq!(format!("{access:?}"), r#"Access { key: Some("set"), viewers: 8, other_machines: false }"#);
    }

    #[test]
    fn the_counters_follow_the_text_format() {
        let c = Counters::default();
        c.viewers.store(2, Relaxed);
        c.frames_skipped.store(17, Relaxed);
        let mut page = String::new();
        c.render_prometheus(&mut page);
        assert_eq!(
            page,
            "# HELP sparkplug_dashboard_viewers Open streams of the dashboard.\n# TYPE sparkplug_dashboard_viewers gauge\nsparkplug_dashboard_viewers 2\n\
             # HELP sparkplug_dashboard_frames_skipped_total Frames a viewer of the dashboard was too slow for.\n\
             # TYPE sparkplug_dashboard_frames_skipped_total counter\nsparkplug_dashboard_frames_skipped_total 17\n"
        );
    }
}

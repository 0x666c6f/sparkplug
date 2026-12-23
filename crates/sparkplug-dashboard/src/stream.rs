//! `GET /v1/telemetry/stream`: the server's numbers as server-sent events.
//!
//! | Event | Data | When |
//! |---|---|---|
//! | `hello` | `Snapshot` | first, and again if the viewer has missed events |
//! | `frame` | `Frame` | as often as the viewer asked for, four times a second at most |
//! | `series`, `anomaly`, `done` | the source's | as they come |
//! | `bye` | `{"reason": "draining"}`, `stopped` or `failed` | last: the response ends with it, and the connection too |
//!
//! Nobody waits for a viewer. The source puts a frame in the place of the one before, and an event into a ring,
//! and goes on. A viewer's stream only runs while its connection has room; then it takes the events it has not
//! had, and after them of the frames the newest. A viewer that the ring has overtaken begins again with a `hello`.
//!
//! A server that stops waits for its open responses. So a stream ends by itself as soon as the engine is over,
//! and tells whoever comes after that the same.
use std::convert::Infallible;
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::task::{ready, Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::{watch, OwnedSemaphorePermit};
use tokio::time::Instant;

use crate::errors::ApiError;
use crate::{header_name, Counters, Inner, Source, Subscription};

/// Frames a second, at most.
pub(crate) const FASTEST: u32 = 4;

/// Frames do not come to the millisecond. One may go this much early, but not all of them.
const SLACK: Duration = Duration::from_millis(50);

/// Opens the stream of a viewer, if there is a place for it.
pub(crate) fn open(d: &Inner, hz: u32) -> Result<Response, ApiError> {
    let Ok(permit) = d.places.clone().try_acquire_owned() else { return Err(ApiError::too_many_viewers(d.access.viewers)) };
    d.counters.viewers.fetch_add(1, Relaxed);
    let place = Place { _permit: permit, counters: d.counters.clone() };
    let viewer = Viewer {
        src: d.src.clone(),
        sub: d.src.subscribe(),
        pace: Pace::new(hz),
        wants_all: hz == FASTEST,
        had: None,
        turn: Turn::Hello { again: false },
        place,
    };
    let headers = [
        (header::CONTENT_TYPE, "text/event-stream"),
        (header::CACHE_CONTROL, "no-store"),
        // It is of no use for another request until the stream has ended, and by then the server is stopping.
        (header::CONNECTION, "close"),
        // nginx would keep events back until it has a few kilobytes of them.
        (header_name("x-accel-buffering"), "no"),
    ];
    Ok((headers, Body::from_stream(Events(Some(Box::pin(viewer.next()))))).into_response())
}

/// A viewer's place, held for as long as its connection lasts.
struct Place {
    _permit: OwnedSemaphorePermit,
    counters: Arc<Counters>,
}

impl Drop for Place {
    fn drop(&mut self) {
        self.counters.viewers.fetch_sub(1, Relaxed);
    }
}

/// What a viewer gets next.
enum Turn {
    /// All there is, for the first time or `again`.
    Hello {
        again: bool,
    },
    /// What changes.
    News,
    /// That it is over, and why.
    Bye(&'static str),
    Nothing,
}

struct Viewer {
    src: Arc<dyn Source>,
    sub: Subscription,
    pace: Pace,
    /// Whether it asked for every frame.
    wants_all: bool,
    /// The number of the frame it had last.
    had: Option<u64>,
    turn: Turn,
    place: Place,
}

impl Viewer {
    /// Its next event, and itself back; `None` after the last one.
    async fn next(mut self) -> Option<(Bytes, Viewer)> {
        loop {
            match self.turn {
                Turn::Hello { again } => {
                    if again {
                        // What is still in the ring is older than the snapshot.
                        self.sub.events = self.sub.events.resubscribe();
                    }
                    self.sub.frames.mark_unchanged();
                    // Only now: what happens in between comes twice, but nothing is missed.
                    let snapshot = self.src.snapshot();
                    let frame = read::<Snapshot>(&snapshot).frame;
                    self.has_had(&frame);
                    self.turn = frame.end().map_or(Turn::News, Turn::Bye);
                    return Some((event("hello", frame.seq, &snapshot), self));
                }
                Turn::News => tokio::select! {
                    biased;
                    // Not while an event waits: on a line that is slower than the frames the next one is always there
                    // already, and the events would come later and later.
                    frame = newest(&mut self.sub.frames, self.pace.next), if self.sub.events.is_empty() => match frame {
                        Some(json) => {
                            let frame = read::<Frame>(&json);
                            self.has_had(&frame);
                            if let Some(why) = frame.end() {
                                self.turn = Turn::Bye(why);
                            }
                            return Some((event("frame", frame.seq, &json), self));
                        }
                        None => self.turn = self.over(),
                    },
                    news = self.sub.events.recv() => match news {
                        Ok(e) if e.name == "hello" => self.turn = Turn::Hello { again: true },
                        Ok(e) => {
                            if e.name == "bye" {
                                self.turn = Turn::Nothing;
                            }
                            return Some((event(e.name, None, &e.data), self));
                        }
                        Err(RecvError::Lagged(_)) => self.turn = Turn::Hello { again: true },
                        Err(RecvError::Closed) => self.turn = self.over(),
                    },
                },
                Turn::Bye(why) => {
                    self.turn = Turn::Nothing;
                    return Some((event("bye", None, &format!("{{\"reason\":\"{why}\"}}")), self));
                }
                Turn::Nothing => return None,
            }
        }
    }

    /// The source has gone, and nobody has said why. Its last frame may, also one that the viewer was not to have yet.
    fn over(&self) -> Turn {
        Turn::Bye(read::<Frame>(&self.sub.frames.borrow()).end().unwrap_or("stopped"))
    }

    fn has_had(&mut self, frame: &Frame) {
        self.pace.gone(Instant::now());
        if let (true, Some(last), Some(seq)) = (self.wants_all, self.had, frame.seq) {
            self.place.counters.frames_skipped.fetch_add(seq.saturating_sub(last.saturating_add(1)), Relaxed);
        }
        self.had = frame.seq;
    }
}

/// The newest frame that the viewer has not had, once it may have one; `None` if there will be no more. May be
/// dropped and called again at any point.
async fn newest(frames: &mut watch::Receiver<Arc<str>>, not_before: Instant) -> Option<Arc<str>> {
    tokio::time::sleep_until(not_before).await;
    frames.changed().await.ok()?;
    Some(frames.borrow_and_update().clone())
}

/// When a viewer may have its next frame: `hz` a second in the long run.
struct Pace {
    every: Duration,
    next: Instant,
}

impl Pace {
    fn new(hz: u32) -> Pace {
        Pace { every: Duration::from_secs(1) / hz, next: Instant::now() }
    }

    /// One has gone now.
    fn gone(&mut self, now: Instant) {
        self.next = (self.next + self.every).max(now + self.every - SLACK);
    }
}

/// What this crate reads of a frame.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Frame {
    seq: Option<u64>,
    state: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Snapshot {
    frame: Frame,
}

impl Frame {
    /// Why this is the last one, if the engine is over.
    fn end(&self) -> Option<&'static str> {
        ["draining", "stopped", "failed"].into_iter().find(|state| *state == self.state)
    }
}

fn read<T: DeserializeOwned + Default>(json: &str) -> T {
    serde_json::from_str(json).unwrap_or_default()
}

/// One event. A line break in the data makes a second `data:` line, which the reader joins to the first again.
fn event(name: &str, id: Option<u64>, data: &str) -> Bytes {
    let mut out = String::with_capacity(data.len() + 64);
    if let Some(id) = id {
        let _ = writeln!(out, "id: {id}");
    }
    let _ = writeln!(out, "event: {name}");
    for line in data.split(['\r', '\n']) {
        let _ = writeln!(out, "data: {line}");
    }
    out.push('\n');
    out.into()
}

/// [`Viewer::next`] on its way.
type Step = Pin<Box<dyn Future<Output = Option<(Bytes, Viewer)>> + Send>>;

/// The events of a viewer as the body of a response: the step that makes the next one, until there is none.
struct Events(Option<Step>);

impl futures_core::Stream for Events {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Some(step) = &mut self.0 else { return Poll::Ready(None) };
        let (event, viewer) = ready!(step.as_mut().poll(cx)).unzip();
        self.0 = viewer.map(|viewer| Box::pin(viewer.next()) as _);
        Poll::Ready(event.map(Ok))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_is_what_the_format_says() {
        assert_eq!(&event("frame", Some(4711), r#"{"seq":4711}"#)[..], b"id: 4711\nevent: frame\ndata: {\"seq\":4711}\n\n");
        assert_eq!(&event("bye", None, "{}")[..], b"event: bye\ndata: {}\n\n");
        // Whatever ends a line ends one in the format too, so none is left inside of the data.
        assert_eq!(&event("done", None, "{\n\"id\":\r\n1}\r")[..], b"event: done\ndata: {\ndata: \"id\":\ndata: \ndata: 1}\ndata: \n\n");
    }

    #[test]
    fn the_end_of_the_engine_is_read_from_a_frame() {
        for (state, end) in [
            ("starting", None),
            ("ready", None),
            ("busy", None),
            ("draining", Some("draining")),
            ("stopped", Some("stopped")),
            ("failed", Some("failed")),
            ("some_day", None),
        ] {
            let json = format!(r#"{{"frame": {{"seq": 3, "state": "{state}", "load": {{"active": 0}}}}, "recent": []}}"#);
            let frame = read::<Snapshot>(&json).frame;
            assert_eq!((frame.seq, frame.end()), (Some(3), end));
        }
        // JSON of another form is passed on as it is.
        for other in ["", "{}", "[]", r#"{"seq": "three", "state": 7}"#] {
            let frame = read::<Frame>(other);
            assert_eq!((frame.seq, frame.end()), (None, None), "{other}");
        }
    }

    /// Plays frames that come at `arrivals` (in ms) for a viewer that always has room, and says when it got one.
    fn play(hz: u32, arrivals: &[u64]) -> Vec<u64> {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut pace = Pace { every: Duration::from_secs(1) / hz, next: start };
        pace.gone(start);
        let (mut got, mut i) = (vec![], 0);
        while i < arrivals.len() {
            // The one that is there when the time has come, or else the next to come.
            let when = pace.next.max(at(arrivals[i]));
            while i < arrivals.len() && at(arrivals[i]) <= when {
                i += 1;
            }
            pace.gone(when);
            got.push((when - start).as_millis() as u64);
        }
        got
    }

    #[test]
    fn a_viewer_gets_as_many_frames_a_second_as_it_asked_for() {
        // As the sampler makes them: four times a second, some a little late.
        let late = [0, 3, 12, 1, 40, 7, 0, 22];
        let arrivals: Vec<u64> = (1..=240).map(|i| 250 * i + late[i as usize % late.len()]).collect();
        let all = play(4, &arrivals);
        assert_eq!(all.len(), 240, "none is left out");
        assert!(all.iter().zip(&arrivals).all(|(got, came)| got - came <= 40), "and none is held for long: {all:?}");
        for hz in 1..=3 {
            let n = play(hz, &arrivals).len() as i64;
            assert!((n - 60 * hz as i64).abs() <= 1, "{n} frames in a minute at {hz} Hz");
        }
        // A source that is faster than it should be does not make a stream faster.
        let flood: Vec<u64> = (1..=60_000).collect();
        for hz in 1..=4 {
            let got = play(hz, &flood);
            assert!((got.len() as i64 - 60 * hz as i64).abs() <= 1, "{} frames in a minute at {hz} Hz", got.len());
        }
        // After a pause nothing is made up for: one goes at once, and the newest of the others when its time has come.
        let pause: Vec<u64> = (1..=40).chain(60_000..60_200).collect();
        assert_eq!(play(4, &pause), [250, 60_000, 60_200]);
    }
}

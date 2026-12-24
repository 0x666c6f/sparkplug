//! The way of a stream's events to its client.
//!
//! One engine thread serves every request, and it waits for a stream whose events nobody takes. So
//! whoever reads those events must never wait for a client: [`Outbox::push`] takes a frame at once,
//! and the connection gets it when it has room. What it has no room for is held here, up to a
//! number of bytes and for as long as the client takes something now and then. A client that does
//! neither has given up its request.
use std::collections::VecDeque;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Bytes;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::mpsc::{channel, Receiver, Sender};
use tokio::time::Instant;

/// Frames the connection may take ahead of what it has written: hyper queues as many itself.
const READY: usize = 16;

/// Why a stream has nobody to go to any more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gone {
    /// The connection is closed.
    Left,
    /// It took nothing for this long, with something there to take.
    Silent(Duration),
    /// It is this many bytes behind.
    Behind(usize),
}

impl std::fmt::Display for Gone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Gone::Left => write!(f, "the client disconnected"),
            Gone::Silent(d) => write!(f, "the client took nothing for {} s", d.as_secs_f64()),
            Gone::Behind(bytes) => write!(f, "the client is {bytes} bytes behind"),
        }
    }
}

/// The server's end of a stream.
pub(crate) struct Outbox {
    ready: Sender<Bytes>,
    /// What the connection has no room for yet, oldest first.
    held: VecDeque<Bytes>,
    held_bytes: usize,
    /// When the connection last took a frame, or when the first held one began to wait.
    moved: Instant,
    /// The most to hold, in bytes.
    limit: usize,
    patience: Option<Duration>,
    whole: Arc<AtomicBool>,
}

/// The connection's end: the body of the response. It ends as broken unless [`Outbox::finish`] was called:
/// whoever comes back to read, or reads what a bug has cut short, must not take it for the whole answer.
pub(crate) struct Frames {
    ready: Receiver<Bytes>,
    whole: Arc<AtomicBool>,
    over: bool,
}

/// A stream whose client may fall `limit` bytes behind and be silent for `patience` (`None`: for ever).
pub(crate) fn outbox(limit: usize, patience: Option<Duration>) -> (Outbox, Frames) {
    let (tx, rx) = channel(READY);
    let whole = Arc::new(AtomicBool::new(false));
    let out = Outbox { ready: tx, held: VecDeque::new(), held_bytes: 0, moved: Instant::now(), limit, patience, whole: whole.clone() };
    (out, Frames { ready: rx, whole, over: false })
}

impl Outbox {
    /// Takes a frame without waiting.
    pub fn push(&mut self, frame: Bytes) -> Result<(), Gone> {
        let frame = if self.held.is_empty() {
            match self.ready.try_send(frame) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Closed(_)) => return Err(Gone::Left),
                Err(TrySendError::Full(frame)) => {
                    self.moved = Instant::now();
                    frame
                }
            }
        } else {
            frame
        };
        self.held_bytes += frame.len();
        self.held.push_back(frame);
        if self.held_bytes > self.limit {
            return Err(Gone::Behind(self.held_bytes));
        }
        Ok(())
    }

    /// Takes a frame of the end of the stream, however long. The limit is for a client that falls further
    /// and further behind; what comes last can repeat the whole answer, and nothing comes after it.
    pub fn push_last(&mut self, frame: Bytes) -> Result<(), Gone> {
        self.limit = usize::MAX;
        self.push(frame)
    }

    /// Whether the connection has taken everything there was.
    pub fn is_clear(&self) -> bool {
        self.held.is_empty()
    }

    /// Hands on what is held as room appears, and resolves only once the client is gone. May be
    /// dropped and called again at any point.
    pub async fn gone(&mut self) -> Gone {
        loop {
            if self.held.is_empty() {
                self.ready.closed().await;
                return Gone::Left;
            }
            if let Err(gone) = self.hand_on().await {
                return gone;
            }
        }
    }

    /// Waits until nothing is held any more.
    pub async fn clear(&mut self) -> Result<(), Gone> {
        while !self.held.is_empty() {
            self.hand_on().await?;
        }
        Ok(())
    }

    /// Hands on the oldest held frame.
    async fn hand_on(&mut self) -> Result<(), Gone> {
        let room = self.ready.reserve();
        // A limit beyond the end of the clock is none.
        let by = self.patience.and_then(|patience| Some((self.moved.checked_add(patience)?, patience)));
        let room = match by {
            None => room.await,
            Some((by, patience)) => match tokio::time::timeout_at(by, room).await {
                Ok(room) => room,
                Err(_) => return Err(Gone::Silent(patience)),
            },
        };
        let room = room.map_err(|_| Gone::Left)?;
        let frame = self.held.pop_front().expect("called with a frame held");
        self.held_bytes -= frame.len();
        room.send(frame);
        self.moved = Instant::now();
        Ok(())
    }

    /// That was all of it.
    pub fn finish(self) {
        self.whole.store(true, Ordering::Release);
    }
}

impl futures_core::Stream for Frames {
    type Item = io::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.ready.poll_recv(cx).map(|frame| match frame {
            Some(frame) => Some(Ok(frame)),
            None if std::mem::replace(&mut self.over, true) || self.whole.load(Ordering::Acquire) => None,
            None => Some(Err(io::Error::other("the answer was broken off"))),
        })
    }
}

#[cfg(test)]
mod tests {
    //! All of them by a clock that moves only while nothing else does: a limit is what it says, however
    //! busy the machine is.
    use tokio::time::timeout;

    use super::*;

    const MS: Duration = Duration::from_millis(1);
    const LIMIT: Duration = Duration::from_secs(30);

    fn frame(i: usize) -> Bytes {
        Bytes::from(format!("{i:04}"))
    }

    async fn next(frames: &mut Frames) -> Option<io::Result<Bytes>> {
        std::future::poll_fn(|cx| futures_core::Stream::poll_next(Pin::new(frames), cx)).await
    }

    /// Why the reader is gone, which nobody has to wait for long.
    async fn gone(out: &mut Outbox) -> Gone {
        timeout(1_000 * LIMIT, out.gone()).await.expect("nobody says that the reader is gone")
    }

    #[tokio::test(start_paused = true)]
    async fn every_frame_arrives_once_and_in_order_however_the_reader_paces_itself() {
        let (mut out, mut frames) = outbox(1 << 20, Some(LIMIT));
        let reader = tokio::spawn(async move {
            let mut got = vec![];
            while let Some(f) = next(&mut frames).await {
                got.push(f.unwrap());
                if got.len() % 97 == 0 {
                    tokio::time::sleep(MS).await;
                }
            }
            got
        });
        for i in 0..1_000 {
            out.push(frame(i)).unwrap();
            if i % 50 == 0 {
                // As the driver does: it hands on while it waits for the next event.
                assert!(timeout(MS, out.gone()).await.is_err(), "the reader is there");
            }
        }
        out.clear().await.unwrap();
        assert!(out.is_clear() && out.held_bytes == 0);
        out.finish();
        assert_eq!(reader.await.unwrap(), (0..1_000).map(frame).collect::<Vec<_>>());
    }

    #[tokio::test(start_paused = true)]
    async fn a_reader_that_takes_nothing_is_gone_after_a_while_and_one_that_takes_something_is_not() {
        let (mut out, mut frames) = outbox(1 << 20, Some(LIMIT));
        // Nothing to take: silence means nothing.
        assert!(timeout(10 * LIMIT, out.gone()).await.is_err());
        (0..READY + 8).for_each(|i| out.push(frame(i)).unwrap());
        // One frame in time, every time: slow, not gone. The waiting is interrupted as the driver's is.
        for i in 0..8 {
            assert!(timeout(LIMIT - MS, out.gone()).await.is_err(), "after {i} frames");
            assert_eq!(next(&mut frames).await.unwrap().unwrap(), frame(i));
        }
        assert!(timeout(MS, out.gone()).await.is_err());
        assert!(out.is_clear());
        // Now it stops.
        (0..8).for_each(|i| out.push(frame(i)).unwrap());
        let since = Instant::now();
        assert_eq!(gone(&mut out).await, Gone::Silent(LIMIT));
        assert!((LIMIT..=LIMIT + MS).contains(&since.elapsed()), "{:?}", since.elapsed());
        assert_eq!(out.clear().await, Err(Gone::Silent(LIMIT)));
        // Whoever reads on finds what was handed over, and then that it is not all.
        drop(out);
        for _ in 0..READY {
            assert!(next(&mut frames).await.unwrap().is_ok());
        }
        assert!(next(&mut frames).await.unwrap().is_err());
        assert!(next(&mut frames).await.is_none());
    }

    /// Whoever wants to wait for ever may say so with the longest time there is.
    #[tokio::test(start_paused = true)]
    async fn a_limit_that_the_clock_does_not_reach_is_none() {
        let (mut out, mut frames) = outbox(1 << 20, Some(Duration::MAX));
        (0..READY + 2).for_each(|i| out.push(frame(i)).unwrap());
        assert!(timeout(1_000 * LIMIT, out.gone()).await.is_err());
        assert_eq!(next(&mut frames).await.unwrap().unwrap(), frame(0));
        assert!(timeout(1_000 * LIMIT, out.clear()).await.is_err(), "one of the two still waits");
        drop(frames);
        assert_eq!(gone(&mut out).await, Gone::Left);
    }

    #[tokio::test(start_paused = true)]
    async fn what_is_held_is_bounded_even_without_a_time_limit() {
        let (mut out, frames) = outbox(40, None);
        (0..READY + 10).for_each(|i| out.push(frame(i)).unwrap());
        assert!(timeout(1_000 * LIMIT, out.gone()).await.is_err());
        assert_eq!(out.push(frame(0)), Err(Gone::Behind(44)));
        drop(frames);
        assert_eq!(gone(&mut out).await, Gone::Left);
        let (mut out, frames) = outbox(40, None);
        drop(frames);
        assert_eq!((out.push(frame(0)), gone(&mut out).await), (Err(Gone::Left), Gone::Left));
    }
}

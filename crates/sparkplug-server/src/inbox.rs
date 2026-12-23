//! The bodies of requests, on their way in.
//!
//! A body has to be whole before it can be read. hyper hands it out in pieces, each a slice of the buffer
//! it was read into: whoever keeps the slices until the last one is there keeps those buffers too, 8 KiB for
//! a packet of a hundred bytes. So a piece is copied, and let go of before the next one is asked for: a body
//! takes no more than twice what has come of it, however it comes.
//!
//! And all of them share one room. When it is used up, a body that grows is not refused: nobody reads on,
//! its client can send no more either, and both go on when others have been read and are gone. But bodies
//! that are all half there would wait for each other for ever. So one at a time, whose turn it is, goes on
//! without room; and since the others wait for it, it has `client_timeout` for the rest, or until there is
//! room for it after all.
//!
//! Together they take the room, one body more, and for each connection the first [`FREE`] bytes and what hyper
//! has read ahead: some hundred KiB, if the client sends fast.
use std::future::{poll_fn, Future};
use std::ops::Deref;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes, HttpBody};
use futures_core::Stream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::{timeout_at, Instant};

/// What each body may take without asking for room: an ordinary request never waits for the large ones.
const FREE: usize = 16 << 10;

/// The room is counted in these: a semaphore gives out no more than a `u32` at once.
const UNIT: usize = 1 << 10;

/// How long the body whose turn it is has for its rest if there is no `client_timeout`: whoever sets none
/// waits for a client for ever, but the other clients should not have to.
const PATIENCE: Duration = Duration::from_secs(30);

/// What a body of `size` takes of the room.
fn units(size: usize) -> usize {
    size.saturating_sub(FREE).div_ceil(UNIT)
}

/// Takes in the bodies of all requests.
pub(crate) struct Inbox {
    /// `--max-body-bytes`.
    most: usize,
    /// In [`UNIT`]s.
    room: Arc<Semaphore>,
    /// For the one body that goes on without room.
    turn: Arc<Semaphore>,
    /// How long that one has for its rest.
    patience: Duration,
}

/// A body, as far as it is there, and its part of the room until it is dropped.
#[derive(Default)]
pub(crate) struct Held {
    // Goes first: the room is free when the memory is.
    bytes: Vec<u8>,
    room: Option<OwnedSemaphorePermit>,
    turn: Option<OwnedSemaphorePermit>,
}

impl Deref for Held {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Held {
    /// What it has of the room.
    fn paid(&self) -> usize {
        self.room.as_ref().map_or(0, OwnedSemaphorePermit::num_permits)
    }

    /// What it lacks of the room to be of this `size`.
    fn owes(&self, size: usize) -> u32 {
        u32::try_from(units(size).saturating_sub(self.paid())).unwrap_or(u32::MAX)
    }

    fn pay(&mut self, room: OwnedSemaphorePermit) {
        match &mut self.room {
            Some(paid) => paid.merge(room),
            none => *none = Some(room),
        }
    }
}

/// Why a body did not get here.
#[derive(Debug)]
pub(crate) enum Lost {
    /// It is larger than `--max-body-bytes`.
    TooLarge,
    /// It was its turn, and it took too long.
    Late,
    /// Its client left while it waited for room.
    Left,
    /// The client broke off, or sent something that is no body.
    Broken(axum::Error),
}

impl Inbox {
    /// With room for so many `bodies` of the largest size.
    pub fn new(bodies: usize, most: usize, client_timeout: Option<Duration>) -> Inbox {
        let room = most.div_ceil(UNIT).saturating_mul(bodies).min(Semaphore::MAX_PERMITS);
        Inbox { most, room: Arc::new(Semaphore::new(room)), turn: Arc::new(Semaphore::new(1)), patience: client_timeout.unwrap_or(PATIENCE) }
    }

    /// Takes in a body. `left` resolves once its client has left, which hyper does not notice while nobody
    /// asks it for the body.
    pub async fn receive(&self, body: Body, left: impl Future<Output = ()>) -> Result<Held, Lost> {
        let size = body.size_hint();
        // A client that says so much is told before it sends it, and is not asked to (`Expect: 100-continue`).
        if size.lower() > self.most as u64 {
            return Err(Lost::TooLarge);
        }
        let whole = size.upper().map_or(self.most, |upper| upper.min(self.most as u64) as usize);
        self.collect(body.into_data_stream(), whole, left).await
    }

    /// Puts together the `pieces` of a body that comes to `whole` bytes, or less.
    async fn collect(&self, pieces: impl Stream<Item = Result<Bytes, axum::Error>>, whole: usize, left: impl Future<Output = ()>) -> Result<Held, Lost> {
        let (mut pieces, mut left) = (pin!(pieces), pin!(left));
        let (mut held, mut by) = (Held::default(), None);
        loop {
            let next = poll_fn(|cx| pieces.as_mut().poll_next(cx));
            let next = match by {
                Some(by) => timeout_at(by, next).await.map_err(|_| Lost::Late)?,
                None => next.await,
            };
            let Some(piece) = next.transpose().map_err(Lost::Broken)? else { return Ok(held) };
            let need = held.len() + piece.len();
            if need > self.most {
                return Err(Lost::TooLarge);
            }
            if need > held.bytes.capacity() {
                // Twice as much every time, or it would be moved with every piece. What a client only says that
                // it will send takes nothing.
                let size = (2 * held.bytes.capacity()).max(FREE).min(whole).max(need);
                let owes = held.owes(size);
                if owes > 0 && held.turn.is_none() {
                    if self.room.available_permits() < owes as usize && self.turn.available_permits() == 0 {
                        tracing::info!(bytes = need, "a request waits with its body: there is no room for more of it until others are read");
                    }
                    tokio::select! {
                        biased;
                        room = self.room.clone().acquire_many_owned(owes) => held.pay(room.expect("never closed")),
                        turn = self.turn.clone().acquire_owned() => {
                            held.turn = Some(turn.expect("never closed"));
                            by = Instant::now().checked_add(self.patience);
                        }
                        () = &mut left => return Err(Lost::Left),
                    }
                }
                held.bytes.reserve_exact(size - held.len());
            }
            held.bytes.extend_from_slice(&piece);
            if held.turn.is_some() {
                // With room for it after all, it is like any other, and the turn is the next one's.
                if let Ok(room) = self.room.clone().try_acquire_many_owned(held.owes(held.bytes.capacity())) {
                    held.pay(room);
                    (held.turn, by) = (None, None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! By a clock that moves only while nothing else does: a limit is what it says, and what waits for ever
    //! is found out at once.
    use std::future::pending;
    use std::io;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use tokio::sync::{mpsc, oneshot};
    use tokio::time::{sleep, timeout};

    use super::*;
    use crate::parser::next_random;

    const MS: Duration = Duration::from_millis(1);
    const LIMIT: Duration = Duration::from_secs(30);
    /// The largest body, and the room there is for four of them.
    const MOST: usize = 1 << 20;
    const ROOM: usize = 4 << 10;

    fn inbox() -> Arc<Inbox> {
        Arc::new(Inbox::new(4, MOST, Some(LIMIT)))
    }

    impl Inbox {
        /// Whether nobody has anything of a room for four.
        fn is_empty(&self) -> bool {
            self.has(ROOM, 1)
        }

        /// Whether there is so much room, and so many turns.
        fn has(&self, room: usize, turns: usize) -> bool {
            (self.room.available_permits(), self.turn.available_permits()) == (room, turns)
        }
    }

    /// `n` bytes of which no two parts are easily taken for each other.
    fn text(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8 ^ (i >> 10) as u8).collect()
    }

    /// Pieces that are all there.
    struct AtOnce<I>(I);

    impl<I: Iterator<Item = Bytes> + Unpin> Stream for AtOnce<I> {
        type Item = Result<Bytes, axum::Error>;

        fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.0.next().map(Ok))
        }
    }

    fn in_pieces(text: &[u8], size: usize) -> AtOnce<impl Iterator<Item = Bytes> + '_> {
        AtOnce(text.chunks(size).map(Bytes::copy_from_slice))
    }

    /// Pieces that somebody sends.
    struct Sent(mpsc::UnboundedReceiver<Result<Bytes, axum::Error>>);

    impl Stream for Sent {
        type Item = Result<Bytes, axum::Error>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.0.poll_recv(cx)
        }
    }

    /// Sends `text` in pieces of `size`, with a pause after each.
    fn sent(text: Vec<u8>, size: usize, pause: Duration) -> Sent {
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            for piece in text.chunks(size) {
                if tx.send(Ok(Bytes::copy_from_slice(piece))).is_err() {
                    return;
                }
                sleep(pause).await;
            }
        });
        Sent(rx)
    }

    #[tokio::test(start_paused = true)]
    async fn a_body_arrives_as_it_was_sent_whatever_its_pieces() {
        let inbox = inbox();
        for len in [0, 1, 300, FREE - 1, FREE, FREE + 1, 5 * FREE, MOST - 1, MOST] {
            let sent = text(len);
            for size in [1, 7, 1_400, FREE, 100_000, MOST] {
                for whole in [len, MOST] {
                    let what = format!("{len} bytes of at most {whole}, in pieces of {size}");
                    let held = inbox.collect(in_pieces(&sent, size), whole, pending()).await.expect(&what);
                    assert!(*held == *sent, "{what}");
                    let takes = held.bytes.capacity();
                    if whole == len {
                        assert_eq!(takes, len, "{what}: no more than is known to come");
                    } else if size <= FREE && len > 0 {
                        assert_eq!(takes, FREE * len.div_ceil(FREE).next_power_of_two(), "{what}: twice as much each time, not a little more with each piece");
                    } else {
                        assert!(takes <= (2 * len).max(FREE), "{what}: takes {takes}");
                    }
                    assert_eq!((held.paid(), held.turn.is_some()), (units(takes), false), "{what}");
                    assert_eq!(inbox.room.available_permits(), ROOM - held.paid(), "{what}");
                    drop(held);
                    assert!(inbox.is_empty(), "{what}");
                }
            }
        }
        // As axum hands it over.
        assert_eq!(*inbox.receive(Body::from("hello"), pending()).await.unwrap(), *b"hello");
        assert_eq!(*inbox.receive(Body::empty(), pending()).await.unwrap(), *b"");
        let body = Body::from_stream(sent(text(5 * FREE), 1_000, MS));
        assert!(*inbox.receive(body, pending()).await.unwrap() == *text(5 * FREE));
    }

    #[tokio::test(start_paused = true)]
    async fn one_byte_too_many_is_too_many() {
        let inbox = inbox();
        let long = text(MOST + 1);
        assert!(matches!(inbox.receive(Body::from(long.clone()), pending()).await, Err(Lost::TooLarge)));
        for size in [1, 1_400, MOST, MOST + 1] {
            let body = Body::from_stream(sent(long.clone(), size, Duration::ZERO));
            assert!(matches!(inbox.receive(body, pending()).await, Err(Lost::TooLarge)), "in pieces of {size}");
            assert!(inbox.is_empty(), "in pieces of {size}");
        }
        assert_eq!(inbox.receive(Body::from(long[1..].to_vec()), pending()).await.unwrap().len(), MOST);
        // A limit below what is free is one all the same.
        let small = Inbox::new(4, 1 << 10, None);
        assert_eq!(small.receive(Body::from(text(1 << 10)), pending()).await.unwrap().len(), 1 << 10);
        assert!(matches!(small.collect(in_pieces(&long[..1_025], 1), 1 << 10, pending()).await, Err(Lost::TooLarge)));
    }

    /// A piece keeps the buffer that hyper read it into, however short it is.
    #[tokio::test(start_paused = true)]
    async fn a_piece_is_let_go_of_before_the_next_is_asked_for() {
        struct Piece {
            _here: Arc<()>,
        }
        impl AsRef<[u8]> for Piece {
            fn as_ref(&self) -> &[u8] {
                &[b' '; 100]
            }
        }
        let here = Arc::new(());
        let pieces = (0..1_000).map(|i| {
            assert_eq!(Arc::strong_count(&here), 1, "at piece {i} one before it is still held");
            Bytes::from_owner(Piece { _here: here.clone() })
        });
        let held = inbox().collect(AtOnce(pieces), MOST, pending()).await.unwrap();
        assert_eq!((held.len(), Arc::strong_count(&here)), (100_000, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn what_is_only_announced_takes_no_room() {
        let inbox = inbox();
        let (tx, rx) = mpsc::unbounded_channel();
        let body = tokio::spawn({
            let inbox = inbox.clone();
            async move { inbox.collect(Sent(rx), MOST, pending()).await.unwrap().len() }
        });
        let mut there = 0;
        for piece in [100, FREE - 100, 1, FREE, 10 * FREE] {
            tx.send(Ok(Bytes::from(text(piece)))).unwrap();
            sleep(MS).await;
            there += piece;
            let taken = ROOM - inbox.room.available_permits();
            assert!(taken <= units(2 * there), "{taken} KiB for {there} of the {MOST} bytes it announced");
            assert_eq!(taken == 0, there <= FREE, "{taken} KiB for {there} bytes");
        }
        drop(tx);
        assert_eq!(body.await.unwrap(), there);
        assert!(inbox.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn without_room_a_small_body_arrives_and_a_large_one_waits() {
        let inbox = inbox();
        let long = text(FREE + 1);
        for others_are_read in [true, false] {
            let mut all = Some(inbox.room.clone().try_acquire_many_owned(ROOM as u32).unwrap());
            let mut turn = Some(inbox.turn.clone().try_acquire_owned().unwrap());
            // Also if nobody knows before the end that it is small.
            for size in [1, 1_400, FREE] {
                for whole in [FREE, MOST] {
                    let body = timeout(MS, inbox.collect(in_pieces(&long[1..], size), whole, pending())).await;
                    assert!(*body.expect("it waits").unwrap() == long[1..], "in pieces of {size}, at most {whole}");
                }
            }
            let mut large = pin!(inbox.collect(in_pieces(&long, 1_400), MOST, pending()));
            assert!(timeout(1_000 * LIMIT, large.as_mut()).await.is_err(), "there is no room for it");
            // It goes on when others are read, or when it is its turn.
            if others_are_read {
                all = None;
            } else {
                turn = None;
            }
            let held = timeout(MS, large).await.expect("it still waits").unwrap();
            assert!(*held == *long);
            assert_eq!((held.paid() > 0, held.turn.is_some()), (others_are_read, !others_are_read));
            drop((held, all, turn));
            assert!(inbox.is_empty());
        }
    }

    /// Twelve bodies of the largest size grow side by side, in a room for four.
    #[tokio::test(start_paused = true)]
    async fn bodies_that_have_no_room_together_arrive_all_the_same() {
        let inbox = inbox();
        for announced in [true, false] {
            let bodies: Vec<_> = (0..12)
                .map(|i| {
                    let (inbox, text) = (inbox.clone(), text(MOST - i));
                    let whole = if announced { text.len() } else { MOST };
                    tokio::spawn(async move {
                        // Each takes longer than anybody may keep the others waiting.
                        let held = inbox.collect(sent(text.clone(), 32 << 10, LIMIT / 30), whole, pending()).await.unwrap();
                        assert!(*held == *text);
                        held.turn.is_some()
                    })
                })
                .collect();
            let mut without_room = 0;
            for body in bodies {
                without_room += usize::from(timeout(100 * LIMIT, body).await.expect("they wait for each other").unwrap());
            }
            assert!(without_room > 0, "there was room for all, which shows nothing");
            assert!(inbox.is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn who_goes_on_without_room_does_not_keep_the_others_waiting_for_ever() {
        for (client_timeout, limit) in [(Some(LIMIT), LIMIT), (Some(LIMIT / 10), LIMIT / 10), (None, PATIENCE)] {
            let inbox = Arc::new(Inbox::new(4, MOST, client_timeout));
            let take = |pieces: Sent| {
                let inbox = inbox.clone();
                tokio::spawn(async move { inbox.collect(pieces, MOST, pending()).await.map(|held| held.len()) })
            };
            // It is never silent for long, and takes more than six times the limit.
            let slow = || sent(text(8 * FREE), 1 << 10, limit / 20);
            // With room for it, it has all the time it wants.
            assert_eq!(take(slow()).await.unwrap().unwrap(), 8 * FREE);
            let all = inbox.room.clone().try_acquire_many_owned(ROOM as u32).unwrap();
            let since = Instant::now();
            let first = take(slow());
            sleep(limit).await;
            let second = take(sent(text(MOST), 1_400, Duration::ZERO));
            // Its turn began with the first byte that it had no room for: the seventeenth of its pieces.
            assert!(matches!(timeout(10 * limit, first).await.expect("it waits for ever").unwrap(), Err(Lost::Late)));
            let took = since.elapsed();
            assert!((16 * limit / 20 + limit..16 * limit / 20 + limit + 40 * MS).contains(&took), "{took:?} with a limit of {limit:?}");
            assert_eq!(timeout(MS, second).await.expect("it still waits").unwrap().unwrap(), MOST);
            drop(all);
            assert!(inbox.is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn who_finds_room_after_all_has_all_the_time_again_and_gives_its_turn_to_the_next() {
        let inbox = inbox();
        let mut all = inbox.room.clone().try_acquire_many_owned(ROOM as u32).unwrap();
        let slow = tokio::spawn({
            let (inbox, pieces) = (inbox.clone(), sent(text(8 * FREE), 1 << 10, LIMIT / 20));
            async move { inbox.collect(pieces, MOST, pending()).await.map(|held| held.len()) }
        });
        // Twenty pieces of it are there. The last four of them have no room, and that is all it lacks.
        sleep(LIMIT - MS).await;
        assert!(inbox.has(0, 0));
        drop(all.split(units(2 * FREE) - 1));
        sleep(LIMIT / 20).await;
        assert!(inbox.has(units(2 * FREE) - 1, 0), "it takes what it needs, or nothing");
        drop(all);
        sleep(LIMIT / 20).await;
        assert!(inbox.has(ROOM - units(2 * FREE), 1));
        // More than five times as long as it had when it was its turn.
        assert_eq!(timeout(6 * LIMIT, slow).await.expect("it waits for ever").unwrap().unwrap(), 8 * FREE);
        assert!(inbox.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn whoever_gives_up_makes_room_for_the_others() {
        const HALF: usize = MOST / 2;
        let inbox = inbox();
        let mut there: Vec<_> = (0..10)
            .map(|_| {
                let (inbox, (tx, rx), (leave, left)) = (inbox.clone(), mpsc::unbounded_channel(), oneshot::channel::<()>());
                tx.send(Ok(Bytes::from(text(HALF)))).unwrap();
                let body = tokio::spawn(async move { inbox.collect(Sent(rx), MOST, async { drop(left.await) }).await.map(|held| held.len()) });
                (tx, leave, body)
            })
            .collect();
        sleep(MS).await;
        let free = || (inbox.room.available_permits(), inbox.turn.available_permits());
        // Eight halves fill the room, the ninth goes on without, and the tenth waits, for what is left of it too.
        let left_over = ROOM - 8 * units(HALF);
        assert!(left_over < units(HALF));
        assert_eq!(free(), (0, 0));
        // Its client leaves.
        let (_tx, leave, tenth) = there.pop().unwrap();
        leave.send(()).unwrap();
        assert!(matches!(tenth.await.unwrap(), Err(Lost::Left)));
        assert_eq!(free(), (left_over, 0));
        // The client of the one whose turn it is breaks off.
        let (tx, _leave, ninth) = there.pop().unwrap();
        tx.send(Err(axum::Error::new(io::Error::other("gone")))).unwrap();
        assert!(matches!(ninth.await.unwrap(), Err(Lost::Broken(e)) if e.to_string() == "gone"));
        assert_eq!(free(), (left_over, 1));
        // The others are dropped where they are, which is what hyper does when it sees that a client has left.
        for (i, (_tx, _leave, body)) in there.into_iter().enumerate() {
            body.abort();
            assert!(body.await.unwrap_err().is_cancelled());
            assert_eq!(free(), (left_over + (i + 1) * units(HALF), 1));
        }
        assert!(inbox.is_empty());
    }

    /// What a client does after some of its pieces.
    #[derive(Clone, Copy, PartialEq)]
    enum Then {
        GoesOn,
        Leaves,
        BreaksOff,
        /// Until the server has had enough of it.
        IsSilent,
    }

    /// Sixty clients of every kind at a time: whatever they do, everybody comes to an end, a body that is said
    /// to be there is there, and in the end nobody has kept anything.
    #[tokio::test(start_paused = true)]
    async fn whatever_the_clients_do_nobody_waits_for_ever_and_all_room_comes_back() {
        let (mut late, mut without_room) = (0, 0);
        for seed in 0..30u64 {
            // Room for one of the largest, and for the one whose turn it is.
            let (inbox, mut state) = (Arc::new(Inbox::new(1, MOST, Some(LIMIT))), seed);
            let mut below = |n: usize| (next_random(&mut state) % n as u64) as usize;
            let mut clients = vec![];
            for _ in 0..60 {
                let len = [FREE, 4 * FREE, MOST][below(3)];
                let (text, size) = (text(below(len) + 1), [100, 1_400, 60_000][below(3)]);
                let whole = if below(2) == 0 { text.len() } else { MOST };
                let (begins, pause) = (below(5_000) as u32 * MS, below(50) as u32 * MS);
                let (at, then) = (below(text.len().div_ceil(size)), [Then::GoesOn, Then::GoesOn, Then::Leaves, Then::BreaksOff, Then::IsSilent][below(5)]);
                let ((tx, rx), (leave, left)) = (mpsc::unbounded_channel(), oneshot::channel::<()>());
                let sending = text.clone();
                tokio::spawn(async move {
                    sleep(begins).await;
                    for (i, piece) in sending.chunks(size).enumerate() {
                        if i == at && then != Then::GoesOn {
                            if then == Then::IsSilent {
                                sleep(LIMIT).await;
                            }
                            drop(tx.send(Err(axum::Error::new(io::Error::other("gone")))));
                            if then == Then::Leaves {
                                let _ = leave.send(());
                            }
                            return;
                        }
                        drop(tx.send(Ok(Bytes::copy_from_slice(piece))));
                        sleep(pause).await;
                    }
                });
                let inbox = inbox.clone();
                clients.push(tokio::spawn(async move {
                    let left = async {
                        if left.await.is_err() {
                            pending().await
                        }
                    };
                    let held = match timeout(100 * LIMIT, inbox.collect(Sent(rx), whole, left)).await.expect("it waits for ever") {
                        Ok(held) => held,
                        Err(Lost::Late) => return (true, false),
                        Err(lost) => {
                            assert!(then != Then::GoesOn, "{lost:?}");
                            return (false, false);
                        }
                    };
                    assert!(then == Then::GoesOn && *held == *text, "{} of {} bytes", held.len(), text.len());
                    assert!(held.turn.is_some() || held.paid() == units(held.bytes.capacity()));
                    // It is read, which takes a while.
                    sleep(20 * MS).await;
                    (false, held.turn.is_some())
                }));
            }
            for client in clients {
                let (was_late, had_no_room) = client.await.unwrap();
                late += usize::from(was_late);
                without_room += usize::from(had_no_room);
            }
            assert!(inbox.has(ROOM / 4, 1), "seed {seed}");
        }
        println!("{late} of 1,800 took too long when it was their turn, {without_room} arrived without room");
        assert!(late > 30 && without_room > 30, "it was seldom full, which shows little: {late}, {without_room}");
    }
}

//! The bounded FIFO queue: admission order for the multi-slot engine (ARCHITECTURE.md §7.3, ADR-003).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::locked;
use super::request::{Event, GenerateRequest};
use crate::error::Rejected;
use crate::ids::RequestId;

pub(crate) struct Queued {
    pub id: RequestId,
    pub req: GenerateRequest,
    pub tx: tokio::sync::mpsc::Sender<Event>,
    pub cancel: Arc<AtomicBool>,
    pub enqueued: Instant,
}

impl Queued {
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst) || self.tx.is_closed()
    }
}

pub(crate) enum Next {
    /// A request to run. It counts as active until [`Fifo::give_back`].
    Request(Box<Queued>),
    /// One whose client left while it waited: to be recorded as done, not run (I2).
    Cancelled(Box<Queued>),
    Stop,
}

struct Inner {
    items: VecDeque<Queued>,
    /// Requests the engine has taken and not given back: each has a slot, but for those that are short of pages.
    active: usize,
    /// Those that wait for pages of the pool that the slots share.
    short_of_pages: SmallVec<[RequestId; 16]>,
    open: bool,
}

impl Inner {
    fn take(&mut self) -> Option<Next> {
        let q = Box::new(self.items.pop_front()?);
        if q.cancelled() {
            return Some(Next::Cancelled(q));
        }
        self.active += 1;
        Some(Next::Request(q))
    }
}

/// Bounded, strictly first-in first-out; cancelled entries are dropped and never run.
///
/// `capacity` bounds the requests that wait for another one to end. The engine takes requests only
/// between two ticks, and a tick can last for seconds: a request that a free slot is there for waits
/// for the engine alone, and takes none of these places. So the queue counts the slots too, and
/// refuses a request only when there is one for each of them and `capacity` more.
pub(crate) struct Fifo {
    inner: Mutex<Inner>,
    cv: Condvar,
    /// Requests active at once: `min(max_concurrency, slots)`.
    pub slots: usize,
    capacity: usize,
}

impl Fifo {
    pub fn new(slots: usize, capacity: usize) -> Self {
        Fifo {
            inner: Mutex::new(Inner { items: VecDeque::new(), active: 0, short_of_pages: SmallVec::new(), open: true }),
            cv: Condvar::new(),
            slots,
            capacity,
        }
    }

    /// Enqueues `q`, calling `on_queued` under the queue lock (so the `Queued` transition is
    /// recorded before the engine can admit it). Cancelled entries are removed to make room and
    /// handed back for the caller to finish; a rejected request is handed back with the reason.
    pub fn push(&self, q: Queued, on_queued: impl FnOnce(&Queued)) -> Result<Vec<Queued>, Box<(Rejected, Queued)>> {
        let mut g = locked(&self.inner);
        if !g.open {
            return Err(Box::new((Rejected::NotAccepting, q)));
        }
        // A live queue can stay in place. Only rebuild the part from the first cancellation on.
        let mut cancelled = Vec::new();
        if let Some(first) = g.items.iter().position(Queued::cancelled) {
            let (gone, live): (Vec<Queued>, Vec<Queued>) = g.items.drain(first..).partition(Queued::cancelled);
            cancelled = gone;
            g.items.extend(live);
        }
        if g.active + g.items.len() >= self.slots + self.capacity {
            drop(g);
            return Err(Box::new((Rejected::QueueFull, q)));
        }
        on_queued(&q);
        g.items.push_back(q);
        self.cv.notify_one();
        Ok(cancelled)
    }

    /// Blocks for the next request; `Stop` once closed and drained by `close`.
    pub fn pop(&self) -> Next {
        let mut g = locked(&self.inner);
        loop {
            if let Some(next) = g.take() {
                return next;
            }
            if !g.open {
                return Next::Stop;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// [`Fifo::pop`] that waits for `wait` at most: `None` if the queue is still empty and open.
    pub fn pop_within(&self, wait: Duration) -> Option<Next> {
        let g = locked(&self.inner);
        drop(self.cv.wait_timeout_while(g, wait, |g| g.items.is_empty() && g.open).unwrap_or_else(PoisonError::into_inner));
        self.try_pop()
    }

    /// The next request without blocking: `None` if the queue is empty and open.
    pub fn try_pop(&self) -> Option<Next> {
        let mut g = locked(&self.inner);
        match g.take() {
            None if !g.open => Some(Next::Stop),
            next => next,
        }
    }

    /// A request the engine took has ended, and its slot is free for the next. Called before its
    /// client hears of the end, so that a client that comes straight back finds the place.
    pub fn give_back(&self, id: RequestId) {
        let mut g = locked(&self.inner);
        g.active -= 1;
        g.short_of_pages.retain(|short| *short != id);
    }

    /// Stops admitting; returns the requests still queued.
    pub fn close(&self) -> Vec<Queued> {
        let mut g = locked(&self.inner);
        g.open = false;
        self.cv.notify_all();
        g.items.drain(..).collect()
    }

    /// Whether request `id` waits, here or for pages: until the moment it counts as active.
    pub fn holds(&self, id: RequestId) -> bool {
        let g = locked(&self.inner);
        g.items.iter().any(|q| q.id == id) || g.short_of_pages.contains(&id)
    }

    /// These of the requests the engine took have no slot yet, and wait until others give pages back.
    pub fn short_of_pages(&self, ids: SmallVec<[RequestId; 16]>) {
        locked(&self.inner).short_of_pages = ids;
    }

    /// The requests that wait, for pages too, and those that have a slot, at one moment.
    pub fn depth(&self) -> (usize, usize) {
        // Cancelled entries stay queued until the engine pops and finishes them (I2).
        let g = locked(&self.inner);
        let short = g.short_of_pages.len();
        (g.items.iter().filter(|x| !x.cancelled()).count() + short, g.active - short)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request, and its client's end.
    fn request(id: u64) -> (Queued, Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let cancel = Arc::new(AtomicBool::new(false));
        (Queued { id: RequestId(id), req: GenerateRequest::greedy(vec![1], 1), tx, cancel: cancel.clone(), enqueued: Instant::now() }, cancel, rx)
    }

    #[test]
    fn the_queue_is_full_when_every_slot_has_a_request_and_capacity_more_wait() {
        let f = Fifo::new(2, 3);
        let mut clients = vec![];
        let mut push = |id| {
            let (q, _, rx) = request(id);
            clients.push(rx);
            f.push(q, |_| ()).map(|purged| purged.len()).map_err(|e| e.0)
        };
        // Nothing is taken yet: two are on their way into the slots, three wait.
        for id in 1..=5 {
            assert_eq!(push(id), Ok(0), "request {id}");
        }
        assert_eq!((push(6), f.depth()), (Err(Rejected::QueueFull), (5, 0)));
        // Taking a request moves it from the queue to a slot; it makes no room for another.
        let taken = |n| matches!(n, Some(Next::Request(_)));
        assert!(f.holds(RequestId(1)) && taken(f.try_pop()));
        assert_eq!((f.holds(RequestId(1)), f.holds(RequestId(2)), f.depth()), (false, true, (4, 1)), "it waits or it is active");
        assert!(matches!(f.pop(), Next::Request(q) if q.id == RequestId(2)));
        assert_eq!((push(7), f.depth()), (Err(Rejected::QueueFull), (3, 2)));
        // An active request that ends does.
        f.give_back(RequestId(1));
        assert_eq!((push(8), push(9), f.depth()), (Ok(0), Err(Rejected::QueueFull), (4, 1)));
    }

    #[test]
    fn a_request_whose_client_left_takes_no_slot() {
        let f = Fifo::new(1, 1);
        let ((a, gone, _a), (b, _, closed), (c, _, _c)) = (request(1), request(2), request(3));
        assert!(f.push(a, |_| ()).is_ok() && f.push(b, |_| ()).is_ok());
        gone.store(true, Ordering::SeqCst);
        assert_eq!(f.depth(), (1, 0));
        assert!(matches!(f.pop(), Next::Cancelled(q) if q.id == RequestId(1)));
        assert_eq!(f.depth(), (1, 0));
        // A closed stream is a client that left as well; the next to come takes its place in the queue.
        drop(closed);
        assert!(f.push(c, |_| ()).is_ok_and(|purged| purged.len() == 1 && purged[0].id == RequestId(2)));
        assert!(matches!(f.try_pop(), Some(Next::Request(q)) if q.id == RequestId(3)));
        assert_eq!((f.depth(), f.try_pop().is_none()), ((0, 1), true));
        assert!(f.close().is_empty() && matches!(f.try_pop(), Some(Next::Stop)) && matches!(f.pop(), Next::Stop));
    }

    #[test]
    fn a_push_preserves_the_order_of_both_live_and_cancelled_requests() {
        let f = Fifo::new(1, 3);
        let [(a, _, _a), (b, gone, _b), (c, _, _c), (d, _, closed), (e, _, _e)] = [1, 2, 3, 4, 5].map(request);
        for q in [a, b, c, d] {
            assert!(f.push(q, |_| ()).is_ok_and(|purged| purged.is_empty()));
        }
        gone.store(true, Ordering::SeqCst);
        drop(closed);
        let ids = |requests: Vec<Queued>| requests.into_iter().map(|q| q.id.0).collect::<Vec<_>>();
        assert!(f.push(e, |_| ()).is_ok_and(|purged| ids(purged) == [2, 4]));
        assert_eq!(ids(f.close()), [1, 3, 5]);
    }

    #[test]
    fn a_bounded_wait_ends_with_a_request_with_the_stop_or_with_its_time() {
        const LONG: Duration = Duration::from_secs(60);
        let started = Instant::now();
        let f = Fifo::new(1, 1);
        assert!(f.pop_within(Duration::from_millis(5)).is_none());
        assert!(started.elapsed() >= Duration::from_millis(5));
        assert!(f.pop_within(Duration::ZERO).is_none());
        let (q, _, _client) = request(7);
        std::thread::scope(|s| {
            let waiting = s.spawn(|| f.pop_within(LONG));
            std::thread::sleep(Duration::from_millis(20));
            assert!(f.push(q, |_| ()).is_ok());
            assert!(matches!(waiting.join().unwrap(), Some(Next::Request(q)) if q.id == RequestId(7)));
            let waiting = s.spawn(|| f.pop_within(LONG));
            std::thread::sleep(Duration::from_millis(20));
            f.close();
            assert!(matches!(waiting.join().unwrap(), Some(Next::Stop)));
        });
        assert!(started.elapsed() < LONG);
    }
}

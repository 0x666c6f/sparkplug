//! The bounded FIFO queue: admission order for the multi-slot engine (ARCHITECTURE.md §7.3, ADR-003).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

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
    Request(Box<Queued>),
    Stop,
}

struct Inner {
    items: VecDeque<Queued>,
    open: bool,
}

/// Bounded, strictly first-in first-out; cancelled entries are dropped and never run.
pub(crate) struct Fifo {
    inner: Mutex<Inner>,
    cv: Condvar,
    capacity: usize,
}

impl Fifo {
    pub fn new(capacity: usize) -> Self {
        Fifo { inner: Mutex::new(Inner { items: VecDeque::new(), open: true }), cv: Condvar::new(), capacity }
    }

    /// Enqueues `q`, calling `on_queued` under the queue lock (so the `Queued` transition is
    /// recorded before the engine can admit it). Cancelled entries are removed to make room and
    /// handed back for the caller to finish; a rejected request is handed back with the reason.
    pub fn push(&self, q: Queued, on_queued: impl FnOnce(&Queued)) -> Result<Vec<Queued>, Box<(Rejected, Queued)>> {
        let mut g = locked(&self.inner);
        if !g.open {
            return Err(Box::new((Rejected::NotAccepting, q)));
        }
        let (cancelled, live): (Vec<Queued>, Vec<Queued>) = g.items.drain(..).partition(|x| x.cancelled());
        g.items.extend(live);
        if g.items.len() >= self.capacity {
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
            // Cancelled entries are handed out too: the engine records them as done without running them.
            if let Some(q) = g.items.pop_front() {
                return Next::Request(Box::new(q));
            }
            if !g.open {
                return Next::Stop;
            }
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The next request without blocking: `None` if the queue is empty and open.
    pub fn try_pop(&self) -> Option<Next> {
        let mut g = locked(&self.inner);
        match g.items.pop_front() {
            Some(q) => Some(Next::Request(Box::new(q))),
            None if !g.open => Some(Next::Stop),
            None => None,
        }
    }

    /// Stops admitting; returns the requests still queued.
    pub fn close(&self) -> Vec<Queued> {
        let mut g = locked(&self.inner);
        g.open = false;
        self.cv.notify_all();
        g.items.drain(..).collect()
    }

    pub fn len(&self) -> usize {
        // Cancelled entries stay queued until the engine pops and finishes them (I2).
        let g = locked(&self.inner);
        g.items.iter().filter(|x| !x.cancelled()).count()
    }
}

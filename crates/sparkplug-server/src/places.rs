//! Who gets a place in the engine: a slot, or one in its queue.
//!
//! The engine runs so many requests, lets so many more wait, and refuses the next one. The place of a
//! request that it ends itself is free before the client hears of the end, so whoever comes straight back
//! finds it. If it is the server that ends one — at a stop string, at a tool call too many, because the
//! client has left — the engine learns of that between two ticks, and a tick can last for seconds. A client
//! that is back by then would be told that the queue is full, by its own last request.
//!
//! So a place on its way back counts as free, for one request each: that waits for it.
//!
//! And a few requests for many choices could take every place there is. The first choice of a request goes
//! where it can; the others may wait in one half of the queue only ([`Places::further`]).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use sparkplug_core::engine::{Event, Generation};
use sparkplug_core::Rejected;
use tokio::sync::mpsc::error::TryRecvError;

#[derive(Default)]
pub(crate) struct Places {
    /// The generations that were given up, as long as the engine may still hold their places.
    given_up: Mutex<VecDeque<Generation>>,
    /// How many of them were forgotten because the engine is done with them.
    returned: AtomicU64,
    /// Further choices of requests that the engine has, and has not begun with.
    further: Arc<AtomicUsize>,
}

/// A further choice of a request on its way into a slot, until this is dropped.
pub(crate) struct Further(Arc<AtomicUsize>);

impl Drop for Further {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// Whether `event` is the last of its generation. The engine takes the place back before it sends that.
fn is_last(event: &Event) -> bool {
    matches!(event, Event::Finished { .. } | Event::Failed(_))
}

/// Whether the engine is done with a generation. Takes everything it has said by now: while a generation
/// is here, its events are in nobody's way.
fn is_back(generation: &mut Generation) -> bool {
    loop {
        match generation.events.try_recv() {
            Ok(event) if is_last(&event) => return true,
            Ok(_) => {}
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => return true,
        }
    }
}

impl Places {
    /// Gives up a generation that the engine may still be at.
    pub fn give_up(&self, generation: Generation) {
        generation.cancel();
        let mut given_up = self.given_up.lock().unwrap();
        given_up.push_back(generation);
        self.forget(&mut given_up);
    }

    /// Forgets the generations that the engine is done with, and whether any is left.
    fn forget(&self, given_up: &mut VecDeque<Generation>) -> bool {
        let before = given_up.len();
        given_up.retain_mut(|generation| !is_back(generation));
        self.returned.fetch_add((before - given_up.len()) as u64, SeqCst);
        !given_up.is_empty()
    }

    /// Calls `submit` until it does not say that the queue is full, or there is no place to wait for.
    pub async fn admit(&self, mut submit: impl FnMut() -> Result<(), Rejected>) -> Result<(), Rejected> {
        loop {
            let returned = self.returned.load(SeqCst);
            match submit() {
                Err(Rejected::QueueFull) => {}
                submitted => return submitted,
            }
            match self.claim() {
                Some(place) => place.back().await,
                // There was one when the engine was asked, and it has come back since.
                None if self.returned.load(SeqCst) != returned => {}
                None => return Err(Rejected::QueueFull),
            }
        }
    }

    /// Leave to ask the engine for a further choice of a request: if fewer than `most` are waiting, or a slot
    /// `is_free`.
    pub fn further(&self, most: usize, is_free: impl FnOnce() -> bool) -> Option<Further> {
        let further = Further(self.further.clone());
        (self.further.fetch_add(1, SeqCst) < most || is_free()).then_some(further)
    }

    /// Whether nobody would be admitted now: the engine is `full()`, and there is no place to wait for.
    pub fn none_left(&self, full: impl Fn() -> bool) -> bool {
        loop {
            let returned = self.returned.load(SeqCst);
            // One that is back is in what the engine says of itself, and is not one to wait for: until the next
            // was given up it would let in a request that the engine refuses.
            if !full() || self.forget(&mut self.given_up.lock().unwrap()) {
                return false;
            }
            // Otherwise one may have come back between the two looks.
            if self.returned.load(SeqCst) == returned {
                return true;
            }
        }
    }

    /// A place on its way back that nobody waits for yet.
    fn claim(&self) -> Option<Claim<'_>> {
        let generation = self.given_up.lock().unwrap().pop_front()?;
        Some(Claim { places: self, generation: Some(generation) })
    }
}

/// One of those places, for the request that waits for it. A request that gives up leaves it to others.
struct Claim<'a> {
    places: &'a Places,
    /// `None` once it is back.
    generation: Option<Generation>,
}

impl Claim<'_> {
    /// Resolves when the engine has the place back.
    async fn back(mut self) {
        if let Some(generation) = &mut self.generation {
            while generation.events.recv().await.is_some_and(|event| !is_last(&event)) {}
        }
        self.generation = None;
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if let Some(generation) = self.generation.take() {
            self.places.given_up.lock().unwrap().push_front(generation);
        }
    }
}

#[cfg(test)]
mod tests {
    use sparkplug_core::engine::request::Usage;
    use sparkplug_core::engine::{FinishReason, Timings};
    use sparkplug_core::testing::scripted_generation;

    use super::*;

    fn last() -> Event {
        Event::Finished { reason: FinishReason::Cancelled, usage: Usage::default(), timings: Timings::default() }
    }

    /// Nothing here takes a moment, unless it waits for ever.
    async fn soon<T>(what: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(std::time::Duration::from_secs(60), what).await.expect("it waits for ever")
    }

    fn started() -> Event {
        Event::Started { prompt_tokens: 1, cached_tokens: 0, queue_wait: Default::default() }
    }

    #[tokio::test]
    async fn a_place_is_there_for_one_claim_until_it_is_back() {
        let places = Places::default();
        assert!(places.claim().is_none());
        let (generation, feed) = scripted_generation(1, 4);
        feed.events.try_send(started()).unwrap();
        places.give_up(generation);
        assert!(feed.cancelled() && feed.events.capacity() == 4, "cancelled, and what it had said is out of the way");
        let claim = places.claim().unwrap();
        assert!(places.claim().is_none(), "it is somebody's");
        drop(claim);
        let mut back = Box::pin(places.claim().unwrap().back());
        tokio::select! {
            biased;
            _ = &mut back => panic!("the engine is not done with it"),
            _ = async { feed.events.send(started()).await.unwrap() } => {}
        }
        drop(back);
        let back = places.claim().expect("whoever stopped waiting left it to others").back();
        feed.events.try_send(last()).unwrap();
        soon(back).await;
        assert!(places.claim().is_none());
    }

    #[tokio::test]
    async fn what_the_engine_is_done_with_is_not_kept() {
        let places = Places::default();
        for i in 0..100 {
            let (generation, feed) = scripted_generation(i, 4);
            // Some had ended by themselves, of some the engine never says anything more.
            if i % 2 == 0 {
                feed.events.try_send(last()).unwrap();
            }
            drop(feed);
            places.give_up(generation);
            assert_eq!(places.given_up.lock().unwrap().len(), 0);
        }
        // One that ends after it was given up goes with the next.
        let (generation, feed) = scripted_generation(100, 4);
        places.give_up(generation);
        assert_eq!(places.given_up.lock().unwrap().len(), 1);
        feed.events.try_send(last()).unwrap();
        let (generation, _feed) = scripted_generation(101, 4);
        places.give_up(generation);
        assert_eq!(places.given_up.lock().unwrap().len(), 1);
    }

    /// The place comes back, and somebody else gives one up, between the engine's no and the look for a
    /// place to wait for: the one that was refused has nothing to wait for, but asks again.
    #[tokio::test]
    async fn a_place_that_came_back_since_the_engine_was_asked_is_not_missed() {
        let places = Places::default();
        let (generation, feed) = scripted_generation(1, 4);
        places.give_up(generation);
        let mut asked = 0;
        let admitted = places.admit(|| {
            asked += 1;
            if asked > 1 {
                return Ok(());
            }
            feed.events.try_send(last()).unwrap();
            let (over, _) = scripted_generation(2, 4);
            places.give_up(over);
            Err(Rejected::QueueFull)
        });
        soon(admitted).await.unwrap();
        assert_eq!(asked, 2);
        // The same for whoever only looks.
        let (generation, feed) = scripted_generation(3, 4);
        places.give_up(generation);
        assert!(!places.none_left(|| true), "it is on its way back");
        feed.events.try_send(last()).unwrap();
        let looked = std::cell::Cell::new(0);
        let full = || {
            looked.set(looked.get() + 1);
            let (over, _) = scripted_generation(4, 4);
            if looked.get() == 1 {
                places.give_up(over);
            }
            looked.get() == 1
        };
        assert!(!places.none_left(full) && looked.get() == 2, "it has come back since");
        assert!(places.none_left(|| true) && !places.none_left(|| false));
        // With nothing on its way back, no is no.
        assert!(matches!(places.admit(|| Err(Rejected::QueueFull)).await, Err(Rejected::QueueFull)));
        assert!(matches!(places.admit(|| Err(Rejected::NotAccepting)).await, Err(Rejected::NotAccepting)));
    }

    /// A place that is back is none to wait for, whoever looks first: a full engine has it already, and
    /// says no to a request that is let in for it.
    #[tokio::test]
    async fn a_place_that_is_back_is_not_one_on_its_way_back() {
        let places = Places::default();
        let (generation, feed) = scripted_generation(1, 4);
        places.give_up(generation);
        assert!(!places.none_left(|| true), "the engine may still be at it");
        feed.events.try_send(last()).unwrap();
        assert!(places.none_left(|| true), "the engine has said that it is done with it");
        assert!(places.claim().is_none() && places.returned.load(SeqCst) == 1, "and it is counted as one that came back");
        // The same for one of which the engine will say nothing more.
        let (generation, feed) = scripted_generation(2, 4);
        places.give_up(generation);
        drop(feed);
        assert!(places.none_left(|| true) && !places.none_left(|| false));
    }

    #[test]
    fn further_choices_have_their_share_and_what_is_free() {
        let places = Places::default();
        let further = |is_free| places.further(2, || is_free);
        let waiting = [further(false), further(false)];
        assert!(waiting.iter().all(Option::is_some));
        assert!(further(false).is_none() && further(false).is_none(), "one that is refused does not count");
        let third = further(true);
        assert!(third.is_some());
        drop(waiting);
        let next = further(false);
        assert!(next.is_some() && further(false).is_none(), "the third still waits, and the next");
    }
}

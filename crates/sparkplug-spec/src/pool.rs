//! A drafter for every stream of a batch (docs/V2_SPEC_TREE.md §7.6).
//!
//! The pool makes its drafters when it is made. A stream takes one with its prompt
//! ([`DrafterPool::admit`]) and has it until it ends ([`release`](DrafterPool::release)) or until the
//! pool takes it back for another ([`evict_idle`](DrafterPool::evict_idle)); its [`Lease`] is void
//! from then on. A drafter forgets one stream before it takes the next, what it learned about
//! acceptance included. So what a stream is offered is a function of its own tokens and of where its
//! own steps ended, whoever had the drafter before it and whoever runs beside it.
//!
//! A stream without a drafter loses speed and not a token. It goes on without lookup drafts, and can
//! be admitted again with all of its tokens once a drafter is free.
use crate::hybrid::{HybridConfig, HybridDrafter};
use crate::{SpecError, TokenId};

/// A stream's hold on one drafter of a [`DrafterPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Lease {
    slot: u32,
    generation: u32,
}

impl Lease {
    /// The slot it is a lease of, below [`DrafterPool::capacity`]. The next stream there has another
    /// lease of the same slot.
    pub fn slot(&self) -> usize {
        self.slot as usize
    }
}

#[derive(Debug, Clone)]
struct Slot {
    drafter: HybridDrafter,
    /// Counts the leases given out: only the last one can be valid.
    generation: u32,
    held: bool,
    /// The pool's clock when the stream last emitted.
    used: u64,
}

/// Drafters for as many streams as it has slots, all of them made at the start.
#[derive(Debug, Clone)]
pub struct DrafterPool {
    slots: Vec<Slot>,
    /// Counts what the streams told the pool.
    clock: u64,
}

impl DrafterPool {
    pub fn new(capacity: usize, cfg: HybridConfig) -> Result<Self, SpecError> {
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err(SpecError::Config("a pool of at least one drafter"));
        }
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(Slot { drafter: HybridDrafter::new(cfg)?, generation: 0, held: false, used: 0 });
        }
        Ok(DrafterPool { slots, clock: 0 })
    }

    pub fn config(&self) -> &HybridConfig {
        self.slots[0].drafter.config()
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Streams that hold a drafter.
    pub fn held(&self) -> usize {
        self.slots.iter().filter(|s| s.held).count()
    }

    /// Bytes held outside the value itself, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        self.slots.capacity() * size_of::<Slot>() + self.slots.iter().map(|s| s.drafter.memory_bytes()).sum::<usize>()
    }

    /// A drafter for a stream whose tokens so far are `tokens`: its prompt, and what it has emitted
    /// if it was here before. `Err(SpecError::Capacity)` when every drafter is held.
    ///
    /// The prediction of a request ([`HybridDrafter::predict`]) belongs where the stream was when it was
    /// told: one that comes back is admitted with the tokens up to there, told it, and then
    /// [`extend`](Self::extend)ed by the rest.
    pub fn admit(&mut self, tokens: &[TokenId]) -> Result<Lease, SpecError> {
        let Some(at) = self.slots.iter().position(|s| !s.held) else {
            return Err(SpecError::Capacity("every drafter of the pool is held"));
        };
        self.clock += 1;
        let slot = &mut self.slots[at];
        slot.drafter.reset();
        slot.drafter.extend(tokens);
        slot.generation = slot.generation.wrapping_add(1);
        (slot.held, slot.used) = (true, self.clock);
        Ok(Lease { slot: at as u32, generation: slot.generation })
    }

    /// The stream has ended.
    pub fn release(&mut self, lease: Lease) -> Result<(), SpecError> {
        self.slot_mut(lease)?.held = false;
        Ok(())
    }

    /// Takes back the drafter whose stream has gone longest without emitting, and returns the lease
    /// that ends with that. `None` when none is held.
    pub fn evict_idle(&mut self) -> Option<Lease> {
        let (at, slot) = self.slots.iter_mut().enumerate().filter(|(_, s)| s.held).min_by_key(|(_, s)| s.used)?;
        slot.held = false;
        Some(Lease { slot: at as u32, generation: slot.generation })
    }

    /// The drafter of a stream. `Err(SpecError::Lease)` when it is no longer that stream's.
    pub fn get(&self, lease: Lease) -> Result<&HybridDrafter, SpecError> {
        match self.slots.get(lease.slot()) {
            Some(s) if s.held && s.generation == lease.generation => Ok(&s.drafter),
            _ => Err(ENDED),
        }
    }

    /// [`get`](Self::get), to ask it for drafts.
    pub fn get_mut(&mut self, lease: Lease) -> Result<&mut HybridDrafter, SpecError> {
        Ok(&mut self.slot_mut(lease)?.drafter)
    }

    /// The tokens a step of the stream emitted.
    pub fn extend(&mut self, lease: Lease, emitted: &[TokenId]) -> Result<(), SpecError> {
        let clock = self.clock + 1;
        let slot = self.slot_mut(lease)?;
        slot.drafter.extend(emitted);
        slot.used = clock;
        self.clock = clock;
        Ok(())
    }

    fn slot_mut(&mut self, lease: Lease) -> Result<&mut Slot, SpecError> {
        match self.slots.get_mut(lease.slot()) {
            Some(s) if s.held && s.generation == lease.generation => Ok(s),
            _ => Err(ENDED),
        }
    }
}

const ENDED: SpecError = SpecError::Lease("the stream no longer holds this drafter");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup::LookupConfig;

    fn cfg() -> HybridConfig {
        HybridConfig { lookup: LookupConfig { capacity: 1 << 10, ..Default::default() }, ..Default::default() }
    }

    fn text(from: TokenId, n: u32) -> Vec<TokenId> {
        (from..from + n).collect()
    }

    #[test]
    fn a_lease_ends_with_its_stream() {
        let mut pool = DrafterPool::new(2, cfg()).unwrap();
        let bytes = pool.memory_bytes();
        let (a, b) = (pool.admit(&text(1, 20)).unwrap(), pool.admit(&text(100, 20)).unwrap());
        assert_ne!(a.slot(), b.slot());
        assert_eq!((pool.held(), pool.capacity()), (2, 2));
        assert!(matches!(pool.admit(&[1]), Err(SpecError::Capacity(_))));
        pool.release(a).unwrap();
        let c = pool.admit(&text(500, 5)).unwrap();
        assert!(c.slot() == a.slot() && c != a, "the slot of the stream that ended");
        // The first stream's lease reaches nothing of the third's.
        assert!(matches!(pool.get(a), Err(SpecError::Lease(_))) && matches!(pool.get_mut(a), Err(SpecError::Lease(_))));
        assert!(matches!(pool.extend(a, &[7]), Err(SpecError::Lease(_))) && matches!(pool.release(a), Err(SpecError::Lease(_))));
        assert_eq!((pool.get(c).unwrap().copies().index().len(), pool.get(b).unwrap().copies().index().len()), (5, 20));
        pool.extend(b, &[7, 8]).unwrap();
        assert_eq!((pool.get(c).unwrap().copies().index().len(), pool.get(b).unwrap().copies().index().len()), (5, 22));
        // Nor does one that has been released, or one of another pool's slot.
        pool.release(c).unwrap();
        assert!(pool.release(c).is_err() && pool.get(Lease { slot: 9, generation: 1 }).is_err());
        assert_eq!((pool.held(), pool.memory_bytes()), (1, bytes));
        assert!(DrafterPool::new(0, cfg()).is_err());
        assert!(DrafterPool::new(1, HybridConfig { max_drafts: 0, ..cfg() }).is_err());
    }

    #[test]
    fn the_stream_that_has_been_idle_longest_is_evicted() {
        let mut pool = DrafterPool::new(3, cfg()).unwrap();
        assert_eq!(pool.evict_idle(), None);
        let [a, b, c] = [1, 2, 3].map(|t| pool.admit(&[t]).unwrap());
        pool.extend(a, &[9]).unwrap();
        pool.extend(c, &[9]).unwrap();
        assert_eq!(pool.evict_idle(), Some(b));
        assert!(pool.get(b).is_err());
        let d = pool.admit(&[4]).unwrap();
        assert_eq!([pool.evict_idle(), pool.evict_idle(), pool.evict_idle(), pool.evict_idle()], [Some(a), Some(c), Some(d), None]);
    }

    /// A stream that comes to a used slot is offered what it would be by a new drafter.
    #[test]
    fn nothing_of_a_stream_is_left_for_the_next_one() {
        let mut pool = DrafterPool::new(1, cfg()).unwrap();
        let doc = text(1_000, 60);
        for round in 0..4 {
            // One that quotes the document and breaks off every time, which is learned from.
            let lease = pool.admit(&doc).unwrap();
            let mut fresh = HybridDrafter::new(cfg()).unwrap();
            fresh.begin(&doc);
            for i in 0..30 + round {
                let step = [&doc[i..i + 6], &[5_000 + i as TokenId]].concat();
                for part in step.chunks(3) {
                    let used = pool.get_mut(lease).unwrap();
                    assert_eq!(used.offer(), fresh.offer(), "round {round}, step {i}");
                    used.observe_mtp(0, true);
                    fresh.observe_mtp(0, true);
                    pool.extend(lease, part).unwrap();
                    fresh.extend(part);
                }
            }
            let used = pool.get(lease).unwrap();
            assert_eq!((used.copies().acceptance(), used.mtp_acceptance(0)), (fresh.copies().acceptance(), fresh.mtp_acceptance(0)));
            assert!(used.mtp_acceptance(0) < 0.2, "there was something to forget");
            assert_eq!(pool.evict_idle(), Some(lease));
        }
    }
}

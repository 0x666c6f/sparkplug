//! `StatePool`: slots, the GDP state ring and GDP checkpoints (ARCHITECTURE.md §3.4, §8).
//!
//! The retention and matching policy is shared code; adapters only provide memory. M0 implements
//! cold leases, in-place prefix reuse from a retained checkpoint, tail and turn checkpoints, and
//! budget-bounded storage. Forking a shared prefix into a fresh slot and anchor checkpoints are M3.
use crate::arch::{GridBitmap, StateGeometry};
use crate::backend::{Backend, Buf, BufSlice, Dev, MemClass, SpkSlotView};
use crate::error::StateError;
use crate::ids::{floor64, Position, SlotId, TokenId};

/// How a request uses the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CachePolicy {
    #[default]
    UseAndStore,
    UseOnly,
    Bypass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointKind {
    Tail,
    Turn,
    Anchor,
}

/// How a lease ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    Cancelled,
    /// Evicts the slot.
    Faulted,
}

/// A slot handed to one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotLease {
    pub slot: SlotId,
    /// Positions `< restored_to` are reused; prefill starts here.
    pub restored_to: Position,
    pub shared_prefix: Position,
    /// The ring entry holding the restored (or zero) GDP state.
    pub ring_base: u32,
    prompt_len: Position,
    store: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub slots: u32,
    pub slots_used: u32,
    pub checkpoints: u32,
    pub checkpoint_capacity: u32,
    pub checkpoints_dropped: u64,
    pub restored_tokens: u64,
}

/// At most this many prefill checkpoints per pass (staging records).
pub const MAX_PASS_CHECKPOINTS: usize = 4;

pub trait StatePool: Send {
    fn geometry(&self) -> &StateGeometry;
    fn acquire(&mut self, prompt: &[TokenId], policy: CachePolicy, sink: &mut dyn Backend) -> Result<SlotLease, StateError>;
    /// Records that positions `< upto` of the leased slot are final: `tokens` are the ids of the
    /// positions committed since the last call.
    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position);
    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap;
    fn store_checkpoint(&mut self, lease: &mut SlotLease, at: Position, kind: CheckpointKind, ring_entry: u8, sink: &mut dyn Backend)
        -> Result<(), StateError>;
    /// Address of the staging records prefill writes its checkpoints to (`MAX_PASS_CHECKPOINTS`).
    fn checkpoint_staging(&self) -> Dev;
    /// Moves checkpoints a prefill pass wrote to staging into the store.
    fn absorb_checkpoints(&mut self, lease: &mut SlotLease, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError>;
    fn release(&mut self, lease: SlotLease, outcome: Outcome);
    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView;
    fn stats(&self) -> PoolStats;
    /// The committed token history of a slot (observability and tests).
    fn history(&self, slot: SlotId) -> Vec<TokenId>;
    /// Retained checkpoints of a slot: `(position, kind, device address)`.
    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConfig {
    pub slots: u32,
    pub capacity_tokens: u64,
    pub checkpoint_budget: u64,
    pub turn_keep: u32,
}

impl Default for PoolConfig {
    fn default() -> Self {
        PoolConfig { slots: 4, capacity_tokens: 131_072, checkpoint_budget: 4 << 30, turn_keep: 8 }
    }
}

struct Slot {
    kv: Vec<Buf>,
    keys: Vec<Buf>,
    history: Vec<TokenId>,
    last_used: u64,
}

#[derive(Clone, Copy)]
struct Record {
    buf: Buf,
    owner: Option<(SlotId, Position, CheckpointKind, u64)>,
}

/// Plain host memory (through a backend's allocator) for the reference backend.
pub struct HostStatePool {
    geom: StateGeometry,
    cfg: PoolConfig,
    slots: Vec<Slot>,
    ring: Buf,
    records: Vec<Record>,
    staging: Option<Buf>,
    clock: u64,
    stats: PoolStats,
}

impl HostStatePool {
    /// Allocates everything up front (ARCHITECTURE.md §6 rule 1).
    pub fn new(geom: StateGeometry, cfg: PoolConfig, backend: &mut dyn Backend) -> Result<Self, StateError> {
        if geom.kv_layers > 16 {
            return Err(StateError::Exhausted("at most 16 KV layers".into()));
        }
        let mut slots = vec![];
        for _ in 0..cfg.slots.max(1) {
            let mut kv = vec![];
            let mut keys = vec![];
            for _ in 0..geom.kv_layers {
                kv.push(backend.alloc(cfg.capacity_tokens * geom.kv_row_bytes as u64, MemClass::State)?);
                keys.push(backend.alloc(cfg.capacity_tokens * geom.index_key_bytes as u64, MemClass::State)?);
            }
            slots.push(Slot { kv, keys, history: vec![], last_used: 0 });
        }
        let rb = geom.recurrent_bytes.max(1);
        let ring = backend.alloc(geom.ring_entries.max(1) as u64 * rb, MemClass::State)?;
        let mut records = vec![];
        let staging = if geom.recurrent_bytes > 0 {
            let n = (cfg.checkpoint_budget / rb).max(4) as usize;
            for _ in 0..n {
                records.push(Record { buf: backend.alloc(rb, MemClass::State)?, owner: None });
            }
            Some(backend.alloc(MAX_PASS_CHECKPOINTS as u64 * rb, MemClass::State)?)
        } else {
            None
        };
        let stats = PoolStats { slots: slots.len() as u32, checkpoint_capacity: records.len() as u32, ..Default::default() };
        Ok(HostStatePool { geom, cfg, slots, ring, records, staging, clock: 0, stats })
    }

    fn ring_entry(&self, e: u32) -> BufSlice {
        self.ring.slice(e as u64 * self.geom.recurrent_bytes, self.geom.recurrent_bytes)
    }

    fn drop_checkpoints(&mut self, slot: SlotId, above: Option<Position>) {
        for r in self.records.iter_mut() {
            if let Some((s, p, _, _)) = r.owner {
                if s == slot && above.is_none_or(|a| p > a) {
                    r.owner = None;
                }
            }
        }
    }

    fn find(&self, slot: SlotId, at: Position) -> Option<usize> {
        self.records.iter().position(|r| matches!(r.owner, Some((s, p, _, _)) if s == slot && p == at))
    }

    /// A free record, evicting by policy: other slots' turn checkpoints (least recently used slot,
    /// oldest first), then this slot's oldest turn checkpoint, then other slots' tails.
    fn free_record(&mut self, slot: SlotId) -> Option<usize> {
        if let Some(i) = self.records.iter().position(|r| r.owner.is_none()) {
            return Some(i);
        }
        let last_used = |s: SlotId| self.slots[s as usize].last_used;
        let pick = |pred: &dyn Fn(SlotId, CheckpointKind) -> bool| {
            self.records
                .iter()
                .enumerate()
                .filter_map(|(i, r)| r.owner.map(|o| (i, o)))
                .filter(|(_, (s, _, k, _))| pred(*s, *k))
                .min_by_key(|(_, (s, _, _, seq))| (last_used(*s), *seq))
                .map(|(i, _)| i)
        };
        let i = pick(&|s, k| s != slot && k != CheckpointKind::Tail)
            .or_else(|| pick(&|s, k| s == slot && k != CheckpointKind::Tail))
            .or_else(|| pick(&|s, _| s != slot))?;
        self.records[i].owner = None;
        Some(i)
    }

    fn put(&mut self, slot: SlotId, at: Position, kind: CheckpointKind, src: BufSlice, sink: &mut dyn Backend) -> Result<(), StateError> {
        let idx = match self.find(slot, at) {
            Some(i) => i,
            None => match self.free_record(slot) {
                Some(i) => i,
                None => {
                    self.stats.checkpoints_dropped += 1;
                    return Ok(());
                }
            },
        };
        sink.copy(self.records[idx].buf.all(), src)?;
        let kind = match self.records[idx].owner {
            Some((_, _, CheckpointKind::Turn, _)) => CheckpointKind::Turn,
            _ => kind,
        };
        self.clock += 1;
        self.records[idx].owner = Some((slot, at, kind, self.clock));
        self.enforce_retention(slot);
        Ok(())
    }

    fn enforce_retention(&mut self, slot: SlotId) {
        for (kind, keep) in [(CheckpointKind::Tail, 2usize), (CheckpointKind::Turn, 2 * self.cfg.turn_keep as usize)] {
            let mut mine: Vec<(usize, Position)> = self
                .records
                .iter()
                .enumerate()
                .filter_map(|(i, r)| match r.owner {
                    Some((s, p, k, _)) if s == slot && k == kind => Some((i, p)),
                    _ => None,
                })
                .collect();
            mine.sort_by_key(|&(_, p)| std::cmp::Reverse(p));
            for &(i, _) in mine.iter().skip(keep) {
                self.records[i].owner = None;
            }
        }
    }
}

impl StatePool for HostStatePool {
    fn geometry(&self) -> &StateGeometry {
        &self.geom
    }

    fn acquire(&mut self, prompt: &[TokenId], policy: CachePolicy, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.clock += 1;
        let l = prompt.len() as Position;
        let store = policy == CachePolicy::UseAndStore;
        // Longest common prefix per slot, and the best restore point at or below it.
        let mut best: Option<(SlotId, Position, Position)> = None;
        if policy != CachePolicy::Bypass && self.geom.recurrent_bytes > 0 {
            for (i, s) in self.slots.iter().enumerate() {
                let h = s.history.iter().zip(prompt).take_while(|(a, b)| a == b).count() as Position;
                if h < 64 {
                    continue;
                }
                let limit = h.min(l.saturating_sub(1));
                let r = self.checkpoints(i as SlotId).iter().map(|c| c.0).filter(|&p| p <= limit).max();
                if let Some(r) = r {
                    if best.is_none_or(|b| r > b.2) {
                        best = Some((i as SlotId, h, r));
                    }
                }
            }
        }
        if let Some((slot, h, r)) = best {
            let src = self.records[self.find(slot, r).unwrap()].buf.all();
            sink.copy(self.ring_entry(0), src)?;
            let s = &mut self.slots[slot as usize];
            s.history.truncate(r as usize);
            s.last_used = self.clock;
            self.drop_checkpoints(slot, Some(r));
            self.stats.restored_tokens += r;
            return Ok(SlotLease { slot, restored_to: r, shared_prefix: h, ring_base: 0, prompt_len: l, store });
        }
        // Cold: the least recently used slot, zero state.
        let slot = (0..self.slots.len()).min_by_key(|&i| self.slots[i].last_used).unwrap() as SlotId;
        self.drop_checkpoints(slot, None);
        let s = &mut self.slots[slot as usize];
        s.history.clear();
        s.last_used = self.clock;
        if self.geom.recurrent_bytes > 0 {
            sink.write(self.ring_entry(0).dev, &vec![0u8; self.geom.recurrent_bytes as usize])?;
        }
        Ok(SlotLease { slot, restored_to: 0, shared_prefix: 0, ring_base: 0, prompt_len: l, store })
    }

    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        let h = &mut self.slots[lease.slot as usize].history;
        h.extend_from_slice(tokens);
        assert_eq!(h.len() as Position, upto, "history must equal the committed length");
    }

    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
        if self.geom.recurrent_bytes == 0 || !lease.store {
            return GridBitmap(0);
        }
        let end = start + len as Position;
        let g0 = GridBitmap::first_grid(start);
        let turn = floor64(lease.prompt_len);
        let tail_from = floor64(end).saturating_sub(64);
        let mut bits = 0u128;
        let mut n = 0;
        let mut p = floor64(end);
        // Newest first, so the cap keeps the most useful positions.
        while p >= g0 && p > start && n < MAX_PASS_CHECKPOINTS {
            if p == turn || p >= tail_from {
                bits |= 1 << ((p - g0) / 64);
                n += 1;
            }
            if p < 64 {
                break;
            }
            p -= 64;
        }
        GridBitmap(bits)
    }

    fn store_checkpoint(
        &mut self,
        lease: &mut SlotLease,
        at: Position,
        kind: CheckpointKind,
        ring_entry: u8,
        sink: &mut dyn Backend,
    ) -> Result<(), StateError> {
        if self.geom.recurrent_bytes == 0 || !lease.store {
            return Ok(());
        }
        let src = self.ring_entry(ring_entry as u32);
        self.put(lease.slot, at, kind, src, sink)
    }

    fn checkpoint_staging(&self) -> Dev {
        self.staging.map_or(0, |b| b.dev)
    }

    fn absorb_checkpoints(&mut self, lease: &mut SlotLease, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        let Some(staging) = self.staging else { return Ok(()) };
        let rb = self.geom.recurrent_bytes;
        let turn = floor64(lease.prompt_len);
        for (k, &p) in positions.iter().enumerate().take(MAX_PASS_CHECKPOINTS) {
            let kind = if p == turn { CheckpointKind::Turn } else { CheckpointKind::Tail };
            self.put(lease.slot, p, kind, staging.slice(k as u64 * rb, rb), sink)?;
        }
        Ok(())
    }

    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        if outcome == Outcome::Faulted {
            self.drop_checkpoints(lease.slot, None);
            let s = &mut self.slots[lease.slot as usize];
            s.history.clear();
            s.last_used = 0;
        }
    }

    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        let s = &self.slots[lease.slot as usize];
        let mut v = SpkSlotView {
            ring: self.ring.dev,
            capacity_tokens: self.cfg.capacity_tokens,
            kv_layers: self.geom.kv_layers as u32,
            ring_entries: self.geom.ring_entries as u32,
            recurrent_bytes: self.geom.recurrent_bytes,
            ..Default::default()
        };
        for (i, (k, ix)) in s.kv.iter().zip(&s.keys).enumerate() {
            v.kv_rows[i] = k.dev;
            v.index_keys[i] = ix.dev;
        }
        v
    }

    fn stats(&self) -> PoolStats {
        let mut s = self.stats.clone();
        s.checkpoints = self.records.iter().filter(|r| r.owner.is_some()).count() as u32;
        s.slots_used = self.slots.iter().filter(|s| !s.history.is_empty()).count() as u32;
        s
    }

    fn history(&self, slot: SlotId) -> Vec<TokenId> {
        self.slots.get(slot as usize).map(|s| s.history.clone()).unwrap_or_default()
    }

    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
        let mut v: Vec<_> = self
            .records
            .iter()
            .filter_map(|r| match r.owner {
                Some((s, p, k, _)) if s == slot => Some((p, k, r.buf.dev)),
                _ => None,
            })
            .collect();
        v.sort_by_key(|c| c.0);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::ReferenceBackend;

    fn geom() -> StateGeometry {
        StateGeometry { kv_layers: 1, kv_row_bytes: 72, index_key_bytes: 20, recurrent_bytes: 256, checkpoint_grid: 64, ring_entries: 4 }
    }

    fn pool(b: &mut ReferenceBackend, budget_records: u64) -> HostStatePool {
        HostStatePool::new(geom(), PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: budget_records * 256, turn_keep: 8 }, b).unwrap()
    }

    #[test]
    fn wanted_checkpoints_are_the_turn_and_the_last_two_grid_positions() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt: Vec<u32> = (0..300).collect();
        let lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        // Pass [0, 300): grid 64…256; turn = 256, tails = 192, 256.
        assert_eq!(p.wanted_checkpoints(&lease, 0, 300).positions(0), vec![192, 256]);
        // Bypass stores nothing.
        let lease2 = p.acquire(&prompt, CachePolicy::Bypass, &mut b).unwrap();
        assert_eq!(p.wanted_checkpoints(&lease2, 0, 300), GridBitmap(0));
    }

    #[test]
    fn a_retained_checkpoint_is_restored_in_place() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt: Vec<u32> = (0..100).collect();
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!(lease.restored_to, 0);
        // Pretend prefill left a recognisable state in ring entry 1 and commit the prompt.
        let ring1 = p.ring_entry(1);
        b.write(ring1.dev, &[7u8; 256]).unwrap();
        p.store_checkpoint(&mut lease, 64, CheckpointKind::Tail, 1, &mut b).unwrap();
        p.commit(&mut lease, &prompt, 100);
        let slot = lease.slot;
        p.release(lease, Outcome::Ok);
        // A prompt extending the history resumes at 64, with the state copied into entry 0.
        let mut longer = prompt.clone();
        longer.extend(500..520);
        let l2 = p.acquire(&longer, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((l2.slot, l2.restored_to, l2.shared_prefix), (slot, 64, 100));
        assert_eq!(b.mem().read(p.ring_entry(0).dev, 256).unwrap(), vec![7u8; 256]);
        assert_eq!(p.history(slot).len(), 64);
        // A faulted lease evicts the slot.
        p.release(l2, Outcome::Faulted);
        assert!(p.history(slot).is_empty() && p.checkpoints(slot).is_empty());
    }

    #[test]
    fn retention_keeps_two_tails_and_the_budget_evicts_other_slots_first() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 4);
        let mut a = p.acquire(&[1; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        for at in [64, 128, 192] {
            p.store_checkpoint(&mut a, at, CheckpointKind::Tail, 0, &mut b).unwrap();
        }
        assert_eq!(p.checkpoints(a.slot).iter().map(|c| c.0).collect::<Vec<_>>(), vec![128, 192]);
        p.store_checkpoint(&mut a, 256, CheckpointKind::Turn, 0, &mut b).unwrap();
        p.store_checkpoint(&mut a, 320, CheckpointKind::Turn, 0, &mut b).unwrap();
        assert_eq!(p.stats().checkpoints, 4);
        let sa = a.slot;
        p.release(a, Outcome::Ok);
        let mut c = p.acquire(&[2; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        assert_ne!(c.slot, sa);
        p.store_checkpoint(&mut c, 64, CheckpointKind::Tail, 0, &mut b).unwrap();
        // The oldest turn checkpoint of the other slot made room; its tails survive.
        let left: Vec<_> = p.checkpoints(sa).iter().map(|x| x.0).collect();
        assert_eq!(left, vec![128, 192, 320]);
    }
}

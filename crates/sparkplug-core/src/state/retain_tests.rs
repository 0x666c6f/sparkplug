//! Hints of requests ([`super::retain`]) in a pool: who gives way to whom, for how long, and that nobody is
//! refused for them.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::*;
use crate::reference::ReferenceBackend;

const RB: u64 = 256;

fn geom() -> StateGeometry {
    StateGeometry { kv_layers: 1, kv_row_bytes: 72, index_key_bytes: 20, recurrent_bytes: RB, checkpoint_grid: 64, ring_entries: 4 }
}

/// `n` tokens of stream `id`: streams share no token.
fn seq(id: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| id * 1_000_000 + i).collect()
}

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

fn hint(priority: CachePriority, ttl: u64) -> CacheRetention {
    CacheRetention { key: None, priority, ttl: (ttl > 0).then(|| secs(ttl)) }
}

fn keyed(name: &str, priority: CachePriority, ttl: u64) -> CacheRetention {
    CacheRetention { key: Some(CacheKey::of(name.as_bytes())), ..hint(priority, ttl) }
}

const NONE: CacheRetention = CacheRetention { key: None, priority: CachePriority::Normal, ttl: None };
const HIGH: CachePriority = CachePriority::High;
const LOW: CachePriority = CachePriority::Low;

/// A pool with a clock that the test moves, driven the way the engine drives one.
struct Rig {
    b: ReferenceBackend,
    p: HostStatePool,
    clock: Arc<AtomicU64>,
}

/// What a request found in the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ran {
    slot: SlotId,
    restored: Position,
    prompt: Position,
}

impl Rig {
    fn new(slots: u32, records: u64) -> Rig {
        Rig::of(PoolConfig { slots, capacity_tokens: 16_384, checkpoint_budget: records * RB, turn_keep: 8 }, RetentionLimits::default(), 0)
    }

    fn of(cfg: PoolConfig, limits: RetentionLimits, ram_tier: u64) -> Rig {
        let mut b = ReferenceBackend::new();
        let clock = Arc::new(AtomicU64::new(0));
        let time = clock.clone();
        let p = HostStatePool::new(geom(), cfg, &mut b).unwrap().with_retention(limits);
        let p = p.with_retention_clock(RetentionClock::from_fn(move || Duration::from_millis(time.load(Ordering::Relaxed))));
        let p = p.with_ram_tier(ram_tier, &mut b).unwrap();
        Rig { b, p, clock }
    }

    /// The same with one pool of `positions` for all slots, where a conversation outlives its slot (ADR-017).
    fn shared(cfg: PoolConfig, positions: u64) -> Rig {
        let mut b = ReferenceBackend::new();
        let p = HostStatePool::shared(geom(), cfg, KvPoolConfig::of(positions), &mut b).unwrap();
        Rig { b, p, clock: Arc::new(AtomicU64::new(0)) }
    }

    /// With anchor checkpoints every `interval` tokens.
    fn anchors(mut self, interval: u32) -> Rig {
        self.p = self.p.with_policy(interval, DEFAULT_FORK_THRESHOLD);
        self
    }

    /// Time passes.
    fn wait(&self, s: u64) {
        self.clock.fetch_add(s * 1_000, Ordering::Relaxed);
    }

    /// Restoring and Prefilling: the lease of a request that has read its prompt.
    fn open(&mut self, prompt: &[u32], hint: &CacheRetention) -> (SlotLease, Ran) {
        self.open_with(prompt, hint, CachePolicy::UseAndStore).unwrap()
    }

    fn open_with(&mut self, prompt: &[u32], hint: &CacheRetention, policy: CachePolicy) -> Result<(SlotLease, Ran), StateError> {
        self.open_as(prompt, hint, policy, true, false)
    }

    fn open_as(&mut self, prompt: &[u32], hint: &CacheRetention, policy: CachePolicy, drafts: bool, child: bool) -> Result<(SlotLease, Ran), StateError> {
        let mut lease = self.p.acquire_with(prompt, policy, drafts, child, &mut self.b)?;
        // As the engine does: the pool hears of a hint only if it asks for something.
        if hint.asks() {
            self.p.retain(&lease, hint);
        }
        let (restored, l) = (lease.restored_to, prompt.len() as Position);
        let mut s = restored;
        while s < l {
            let len = self.p.prefill_pass_rows(&lease, s, 8_192);
            let positions = self.p.wanted_checkpoints(&lease, s, len).positions(s);
            self.p.absorb_checkpoints(&mut lease, &positions, &mut self.b).unwrap();
            self.p.ensure_kv(&lease, s + len as Position, &mut self.b).unwrap();
            self.p.commit(&mut lease, &prompt[s as usize..(s + len as Position) as usize], s + len as Position);
            s += len as Position;
        }
        let ran = Ran { slot: lease.slot, restored, prompt: l };
        Ok((lease, ran))
    }

    /// Decoding and Finalizing: every token of the answer but the last is fed back and committed.
    fn close(&mut self, mut lease: SlotLease, prompt: &[u32], answer: &[u32]) {
        let mut n = prompt.len() as Position;
        for &t in &answer[..answer.len().saturating_sub(1)] {
            n += 1;
            self.p.ensure_kv(&lease, n, &mut self.b).unwrap();
            self.p.commit(&mut lease, &[t], n);
            if n % 64 == 0 {
                self.p.store_checkpoint(&mut lease, n, CheckpointKind::Tail, 0, &mut self.b).unwrap();
            }
        }
        self.p.release(lease, Outcome::Ok);
    }

    /// One request from its prompt to its end.
    fn turn(&mut self, prompt: &[u32], answer: &[u32], hint: &CacheRetention) -> Ran {
        let (lease, ran) = self.open(prompt, hint);
        self.close(lease, prompt, answer);
        ran
    }

    /// A conversation of one turn, of stream `id`: 200 tokens of prompt and 40 of answer.
    fn short(&mut self, id: u32, hint: &CacheRetention) -> Ran {
        self.turn(&seq(id, 200), &seq(id + 500, 40), hint)
    }

    /// Whether a slot still has a prefix of the conversation of stream `id`.
    fn holds(&self, id: u32) -> bool {
        (0..self.p.stats().slots).any(|slot| self.p.history(slot).first() == Some(&(id * 1_000_000)))
    }

    fn kept(&self, slot: SlotId) -> Option<(CachePriority, u64)> {
        self.p.retention(slot).map(|(_, priority, left)| (priority, left.as_secs()))
    }
}

#[test]
fn without_a_hint_the_conversation_that_waits_is_the_first_to_go_and_with_one_the_last() {
    for kept in [false, true] {
        let mut r = Rig::new(3, 64);
        let main = if kept { hint(HIGH, 600) } else { NONE };
        let first = r.short(1, &main);
        // Sub-agents come and go while the conversation waits for its tool: more of them than there are slots.
        for sub in 2..=6 {
            r.wait(1);
            let ran = r.short(sub, &NONE);
            assert_eq!(ran.restored, 0);
            assert_eq!(ran.slot == first.slot, !kept && [4].contains(&sub), "sub-agent {sub} in slot {}", ran.slot);
        }
        assert_eq!(r.holds(1), kept);
        // The conversation goes on: all it had is there, or nothing.
        let next = [seq(1, 200), seq(501, 40), seq(1, 100)].concat();
        let ran = r.turn(&next, &seq(502, 40), &main);
        assert_eq!(ran.restored, if kept { 192 } else { 0 });
        assert!(ran.slot == first.slot || !kept);
        // The sub-agents gave way to each other in the order they were used, as they do without hints.
        assert_eq!([2, 3, 4, 5, 6].map(|sub| r.holds(sub)), [false, false, false, true, true]);
    }
}

#[test]
fn a_low_priority_goes_before_what_was_used_longer_ago() {
    let mut r = Rig::new(3, 64);
    r.short(1, &NONE);
    r.short(2, &NONE);
    let sub = r.short(3, &hint(LOW, 0));
    assert_eq!(r.kept(sub.slot), Some((LOW, 300)), "a priority without a lifetime has the pool's");
    // The most recently used slot is the one that goes.
    assert_eq!(r.short(4, &NONE).slot, sub.slot);
    assert_eq!([1, 2, 3, 4].map(|id| r.holds(id)), [true, true, false, true]);
    // And among those of low priority, the one that runs out first. An empty slot comes before either.
    let mut r = Rig::new(3, 64);
    let (a, b) = (r.short(1, &hint(LOW, 60)), r.short(2, &hint(LOW, 30)));
    assert_eq!((a.slot, b.slot, r.short(3, &NONE).slot), (0, 1, 2));
    assert_eq!(r.short(4, &NONE).slot, b.slot);
    assert_eq!(r.short(5, &NONE).slot, a.slot);
}

#[test]
fn a_hint_that_has_run_out_leaves_its_slot_in_the_order_of_use() {
    let mut r = Rig::new(3, 64);
    let main = r.short(1, &hint(HIGH, 60));
    let (a, b) = (r.short(2, &NONE), r.short(3, &NONE));
    assert_eq!(r.kept(main.slot), Some((HIGH, 60)));
    r.wait(59);
    assert_eq!(r.kept(main.slot), Some((HIGH, 1)));
    // While it lives the others give way, the least recently used first.
    assert_eq!(r.short(4, &NONE).slot, a.slot);
    r.wait(1);
    assert_eq!(r.kept(main.slot), None, "sixty seconds after its request ended");
    // Now it is the least recently used of all, and goes as it would have without a hint.
    assert_eq!(r.short(5, &NONE).slot, main.slot);
    assert_eq!(r.short(6, &NONE).slot, b.slot);
}

#[test]
fn a_lifetime_begins_when_the_request_ends_and_is_never_longer_than_the_pool_allows() {
    let limits = RetentionLimits { max_ttl: secs(120), default_ttl: secs(45), max_slots_per_key: 0 };
    let mut r = Rig::of(PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 32 * RB, turn_keep: 8 }, limits, 0);
    let (prompt, answer) = (seq(1, 200), seq(2, 40));
    let (lease, ran) = r.open(&prompt, &hint(HIGH, 86_400));
    assert_eq!(r.kept(ran.slot), Some((HIGH, 120)), "a day is clamped to two minutes");
    r.wait(1_000);
    assert_eq!(r.kept(ran.slot), Some((HIGH, 120)), "a request that runs uses none of it up");
    r.close(lease, &prompt, &answer);
    r.wait(119);
    assert_eq!(r.kept(ran.slot), Some((HIGH, 1)));
    r.wait(1);
    assert_eq!(r.kept(ran.slot), None);
    assert_eq!(r.short(3, &hint(LOW, 0)).slot, 1);
    assert_eq!(r.kept(1), Some((LOW, 45)));
    // The next request of the conversation says nothing, and the slot has no hint.
    let again = r.turn(&[seq(1, 200), seq(2, 40), seq(1, 10)].concat(), &seq(2, 10), &NONE);
    assert_eq!((again.slot, again.restored, r.kept(again.slot)), (ran.slot, 192, None));
}

#[test]
fn a_pool_with_hints_turned_off_treats_every_request_alike() {
    let limits = RetentionLimits { max_ttl: Duration::ZERO, ..RetentionLimits::default() };
    let mut r = Rig::of(PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 32 * RB, turn_keep: 8 }, limits, 0);
    let main = r.short(1, &hint(HIGH, 600));
    assert_eq!(r.kept(main.slot), None);
    r.short(2, &NONE);
    assert_eq!(r.short(3, &NONE).slot, main.slot, "the least recently used");
}

#[test]
fn a_request_gets_its_slot_when_every_idle_one_is_kept() {
    // Each conversation has a key of its own, so each may keep its slot.
    let mut r = Rig::new(4, 64);
    let ttls = [600, 300, 900, 450];
    let slots: Vec<SlotId> = (0..4).map(|i| r.short(i + 1, &keyed(&format!("conversation {i}"), HIGH, ttls[i as usize])).slot).collect();
    assert!(slots.iter().all(|&slot| r.kept(slot).is_some()));
    // The fifth is not refused: the hint that runs out first gives way, whenever it was used.
    let fifth = r.short(9, &NONE);
    assert_eq!((fifth.slot, fifth.restored), (slots[1], 0));
    // What has no hint goes before what has one, also for a request that brings a hint of its own.
    assert_eq!(r.short(10, &keyed("another", HIGH, 5)).slot, slots[1]);
    // Every slot is kept again, and again the next request has the one whose hint runs out first.
    assert_eq!(r.short(11, &NONE).slot, slots[1]);
    r.wait(450);
    // A hint has run out since: its slot is one without, and older than the slot of the last request.
    assert_eq!(r.kept(slots[3]), None);
    assert_eq!(r.short(12, &NONE).slot, slots[3]);
    assert_eq!(r.short(13, &NONE).slot, slots[1]);
    assert_eq!((r.kept(slots[0]), r.kept(slots[2])), (Some((HIGH, 150)), Some((HIGH, 450))));
    assert_eq!(r.p.stats().slots_leased, 0);
}

#[test]
fn every_slot_can_be_in_use_at_once_whatever_the_hints() {
    let mut r = Rig::new(3, 64);
    for id in 1..=3 {
        r.short(id, &keyed(&format!("k{id}"), HIGH, 600));
    }
    // Three requests at a time take the three kept slots; a fourth waits for a slot as it always did.
    let prompts: Vec<Vec<u32>> = (10..13).map(|id| seq(id, 150)).collect();
    let leases: Vec<(SlotLease, Ran)> = prompts.iter().map(|p| r.open(p, &NONE)).collect();
    assert_eq!(r.p.stats().slots_leased, 3);
    assert!(matches!(r.open_with(&seq(20, 100), &hint(HIGH, 600), CachePolicy::UseAndStore), Err(StateError::Exhausted(_))));
    for ((lease, _), prompt) in leases.into_iter().zip(&prompts) {
        r.close(lease, prompt, &seq(30, 20));
    }
    assert_eq!(r.p.stats().slots_leased, 0);
}

#[test]
fn one_group_keeps_no_more_than_its_share_of_the_slots() {
    let mut r = Rig::new(4, 64);
    // One client asks for everything, under one key: half of the slots are its to keep.
    let greedy: Vec<SlotId> = (1..=4).map(|id| r.short(id, &keyed("greedy", HIGH, 3_600)).slot).collect();
    assert_eq!(greedy.iter().map(|&slot| r.kept(slot).is_some()).collect::<Vec<_>>(), [false, false, true, true], "the two used last");
    // So two conversations of others find room without touching what it keeps, and stay.
    let (a, b) = (r.short(5, &NONE), r.short(6, &NONE));
    assert_eq!((a.slot, b.slot), (greedy[0], greedy[1]));
    // It comes again with more: its own oldest loses the hint, nobody else's slot is taken for long.
    let more = r.short(7, &keyed("greedy", HIGH, 3_600));
    assert_eq!(more.slot, a.slot, "the least recently used slot without a hint");
    assert_eq!([greedy[2], greedy[3], more.slot].map(|slot| r.kept(slot).is_some()), [false, true, true]);
    // Requests without a key are one group too.
    let mut r = Rig::new(4, 64);
    let anonymous: Vec<SlotId> = (1..=4).map(|id| r.short(id, &hint(HIGH, 3_600)).slot).collect();
    assert_eq!(anonymous.iter().filter(|&&slot| r.kept(slot).is_some()).count(), 2);
    // And a pool can be told another share.
    let limits = RetentionLimits { max_slots_per_key: 3, ..RetentionLimits::default() };
    let mut r = Rig::of(PoolConfig { slots: 4, capacity_tokens: 4_096, checkpoint_budget: 64 * RB, turn_keep: 8 }, limits, 0);
    let slots: Vec<SlotId> = (1..=4).map(|id| r.short(id, &keyed("greedy", HIGH, 3_600)).slot).collect();
    assert_eq!(slots.iter().filter(|&&slot| r.kept(slot).is_some()).count(), 3);
}

/// A client that names no key and calls its sub-agents low gives something up. That is not counted against the
/// conversation it wants kept, which was used longer ago than any of them.
#[test]
fn what_a_group_calls_low_takes_nothing_of_its_share() {
    let mut r = Rig::new(4, 64);
    let main = r.short(1, &hint(HIGH, 3_600));
    let subs: Vec<SlotId> = (10..16).map(|id| r.short(id, &hint(LOW, 3_600)).slot).collect();
    assert!(!subs.contains(&main.slot) && r.kept(main.slot).is_some());
    assert_eq!((0..4).filter(|&slot| r.kept(slot).is_some_and(|kept| kept.0 == LOW)).count(), 3, "all of them stay low");
    for id in 20..26 {
        r.short(id, &NONE);
    }
    assert!(r.holds(1));
    // The same in the RAM tier.
    let mut r = tiered(40);
    r.turn(&seq(1, 500), &seq(51, 20), &hint(HIGH, 3_600));
    for id in 10..14 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &hint(LOW, 3_600));
    }
    for id in 20..24 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &NONE);
    }
    let held: Vec<u32> = r.p.ram_tier_prefixes(false).iter().map(|p| p[0] / 1_000_000).collect();
    assert!(held.contains(&1) && !held.iter().any(|id| (10..14).contains(id)), "{held:?}");
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

/// One key for all of an agent's requests, and every one of them asks to be kept: what stands higher is not what the
/// group gives up for being used longer ago.
#[test]
fn a_group_gives_up_its_lower_hints_before_its_higher_ones() {
    let normal = keyed("agent", CachePriority::Normal, 3_600);
    let mut r = Rig::new(4, 64);
    let main = r.short(1, &keyed("agent", HIGH, 3_600));
    for id in 10..16 {
        r.short(id, &normal);
    }
    let kept: Vec<CachePriority> = (0..4).filter_map(|slot| r.kept(slot)).map(|kept| kept.0).collect();
    assert_eq!((r.kept(main.slot).map(|kept| kept.0), kept.len()), (Some(HIGH), 2), "{kept:?}");
    for id in 20..26 {
        r.short(id, &NONE);
    }
    assert!(r.holds(1));
    // The same in the RAM tier, whose half holds two of these and no third.
    let mut r = tiered(40);
    r.turn(&seq(1, 500), &seq(51, 20), &keyed("agent", HIGH, 3_600));
    for id in 10..14 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &normal);
    }
    for id in 20..24 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &NONE);
    }
    assert!(r.p.ram_tier_prefixes(false).iter().any(|p| p[0] == 1_000_000));
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

#[test]
fn a_request_that_bypasses_the_cache_keeps_nothing() {
    let mut r = Rig::new(2, 32);
    let prompt = seq(1, 200);
    let (lease, ran) = r.open_with(&prompt, &hint(HIGH, 600), CachePolicy::Bypass).unwrap();
    assert_eq!(r.kept(ran.slot), None);
    r.close(lease, &prompt, &seq(2, 10));
    // Its slot is the first to be used again, before one that was never used.
    assert_eq!((ran.slot, r.short(3, &NONE).slot), (0, 0));
}

#[test]
fn a_sub_agent_that_shares_the_instructions_does_not_rewind_the_conversation_that_is_kept() {
    for kept in [false, true] {
        let mut r = Rig::new(2, 64).anchors(256);
        let system = seq(1, 320);
        let main = [system.clone(), seq(2, 400)].concat();
        let first = r.turn(&main, &seq(3, 100), &if kept { hint(HIGH, 600) } else { NONE });
        let other = r.short(8, &NONE);
        // It begins like the conversation and is no turn of it. The conversation's slot is the least recently used
        // one, so without a hint the prefix is used where it lies, and the conversation ends there. With one the
        // prefix is copied into the slot that gives way first.
        let sub = r.turn(&[system.clone(), seq(4, 200)].concat(), &seq(5, 30), &NONE);
        assert_eq!(sub.restored, 256);
        assert_eq!(sub.slot, if kept { other.slot } else { first.slot });
        // What is left of the conversation without a hint is what the sub-agent kept where it parted from it.
        let next = [main.clone(), seq(3, 100), seq(6, 50)].concat();
        assert_eq!(r.turn(&next, &seq(7, 20), &NONE).restored, if kept { 768 } else { 320 });
    }
}

/// What a kept conversation goes on from outlasts what others go on from. What it has beyond that goes when it is its turn by
/// use, as without a hint.
#[test]
fn a_hint_keeps_the_checkpoints_that_the_next_turn_needs_and_no_others() {
    for kept in [false, true] {
        // Room for two long conversations and no third.
        let cfg = PoolConfig { slots: 4, capacity_tokens: 4_096, checkpoint_budget: 13 * RB, turn_keep: 8 };
        let mut r = Rig::of(cfg, RetentionLimits::default(), 0).anchors(256);
        let hinted = if kept { hint(HIGH, 600) } else { NONE };
        let at = |r: &Rig, slot: SlotId| r.p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
        // Answers of more than two strips: both tails lie in them, and the next prompt parts from the slot before those.
        let (main, other) = (seq(1, 1_100), seq(2, 700));
        let a = r.turn(&main, &seq(101, 200), &hinted).slot;
        let b = r.turn(&other, &seq(102, 200), &NONE).slot;
        assert_eq!((at(&r, a), at(&r, b)), (vec![256, 512, 768, 1_024, 1_088, 1_216, 1_280], vec![256, 512, 640, 768, 832, 896]), "the budget is used up");
        // A third conversation needs records, one after the other: the three that the first can spare and the one of the
        // second, and then its own. The hint changes nothing in this.
        let c = r.turn(&seq(3, 1_600), &seq(103, 10), &NONE).slot;
        assert_eq!((at(&r, a), at(&r, b)), (vec![1_024, 1_088, 1_216, 1_280], vec![512, 640, 768, 832, 896]));
        assert_eq!(at(&r, c), [512, 1_024, 1_536, 1_600]);
        // The fourth finds one to spare, and needs three more: they come from those that give way first.
        let d = r.turn(&seq(4, 1_600), &seq(104, 10), &NONE).slot;
        assert_eq!((at(&r, c), at(&r, d)), (vec![1_024, 1_536, 1_600], vec![1_024, 1_280, 1_536, 1_600]));
        if kept {
            assert_eq!((at(&r, a), at(&r, b)), (vec![1_024, 1_088, 1_216, 1_280], vec![832, 896]));
        } else {
            assert_eq!((at(&r, a), at(&r, b)), (vec![1_216, 1_280], vec![512, 768, 832, 896]));
        }
        // The next turn, with an answer other than the slot has.
        let ran = r.turn(&[main, seq(9, 300)].concat(), &seq(10, 5), &hinted);
        assert_eq!(ran.restored, if kept { 1_088 } else { 0 });
    }
}

/// Eight conversations take turns, on eight slots or on three with a shared pool of pages, where each outlives its slot. The
/// budget has room for what all of them go on from and for some of their anchors. So every one goes on from the end of its last
/// prompt: a conversation loses its place to nobody's anchors.
#[test]
fn no_conversation_loses_its_place_to_the_anchors_of_another() {
    let cfg = |slots| PoolConfig { slots, capacity_tokens: 4_096, checkpoint_budget: 48 * RB, turn_keep: 8 };
    for mut r in [Rig::of(cfg(8), RetentionLimits::default(), 0), Rig::shared(cfg(3), 65_536)].map(|r| r.anchors(128)) {
        let mut talks: Vec<Vec<u32>> = (1..=8).map(|id| seq(id, 1_500)).collect();
        for turn in 0..4 {
            for (i, prompt) in talks.iter_mut().enumerate() {
                let id = 100 + 10 * turn + i as u32;
                // The next prompt has not the answer the slot has, so both tails are of no use to it.
                let ran = r.turn(prompt, &seq(id, 200), &NONE);
                assert_eq!(ran.restored, if turn == 0 { 0 } else { floor64(ran.prompt - 100) }, "conversation {i}, turn {turn}");
                prompt.extend(seq(id + 500, 100));
            }
        }
        let st = r.p.stats();
        assert!(st.checkpoints_evicted > 0 && st.anchor_checkpoints > 0, "{st:?}");
    }
}

/// What a `low` priority has goes whole before anybody else gives up an anchor, and a request of that priority has what it
/// needs all the same while it runs.
#[test]
fn a_low_priority_gives_up_its_place_before_others_give_up_anchors() {
    let cfg = PoolConfig { slots: 3, capacity_tokens: 4_096, checkpoint_budget: 15 * RB, turn_keep: 8 };
    let mut r = Rig::of(cfg, RetentionLimits::default(), 0).anchors(256);
    let at = |r: &Rig, slot: SlotId| r.p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
    let other = r.turn(&seq(1, 1_100), &seq(101, 200), &NONE).slot;
    let low = r.turn(&seq(2, 700), &seq(102, 200), &hint(LOW, 600)).slot;
    let (whole, had) = (at(&r, other), at(&r, low));
    assert_eq!((whole.len(), had), (7, vec![256, 512, 640, 768, 832, 896]));
    // The third conversation needs seven records. Two are free, the low one gives four, and only then comes an anchor of the other.
    let (third, _) = r.open(&seq(3, 1_600), &hint(LOW, 600));
    assert_eq!((at(&r, other), at(&r, low)), ([&whole[1..]].concat(), vec![832, 896]));
    assert_eq!(at(&r, third.slot), [256, 512, 768, 1_024, 1_280, 1_536, 1_600]);
    r.close(third, &seq(3, 1_600), &seq(103, 10));
}

/// One user with two agents that each wait for a sub-agent: the long conversations of the agents are kept by a hint, and
/// their sub-agents call in turns. Every checkpoint that one of these needs is newer than those the agents can spare.
#[test]
fn what_is_kept_by_a_hint_leaves_running_agents_their_checkpoints() {
    let cfg = PoolConfig { slots: 6, capacity_tokens: 16_384, checkpoint_budget: 36 * RB, turn_keep: 8 };
    let mut r = Rig::of(cfg, RetentionLimits::default(), 0).anchors(256);
    let mains: Vec<Vec<u32>> = vec![seq(1, 4_400), seq(2, 4_400)];
    let key = |i: usize| keyed(&format!("conversation {i}"), CachePriority::Normal, 3_600);
    for (i, main) in mains.iter().enumerate() {
        r.turn(main, &seq(100 + i as u32, 200), &key(i));
    }
    assert!(r.p.stats().checkpoints_evicted > 0, "their anchors alone fill the budget");
    let mut agents = [seq(3, 900), seq(4, 900)];
    for turn in 0..6 {
        for (i, prompt) in agents.iter_mut().enumerate() {
            r.wait(5);
            let id = 200 + 10 * turn + i as u32;
            let ran = r.turn(prompt, &seq(id, 200), &NONE);
            // It parts from its slot where the answer began, so it goes on from the end of the prompt before.
            assert_eq!(ran.restored, if turn == 0 { 0 } else { floor64(ran.prompt - 300) }, "agent {i}, turn {turn}");
            prompt.extend(seq(id + 500, 300));
        }
    }
    for (i, main) in mains.iter().enumerate() {
        let ran = r.turn(&[main.clone(), seq(900 + i as u32, 300)].concat(), &seq(910, 5), &key(i));
        assert_eq!(ran.restored, 4_352, "conversation {i}");
    }
}

/// More conversations than slots, most of them kept by a hint. The agents that call again and again keep the slots they
/// work in, and the conversation that has waited longest gives way, as it would without a hint.
#[test]
fn a_hint_does_not_have_the_agents_at_work_evict_each_other() {
    let mut r = Rig::new(4, 64);
    let mains: Vec<SlotId> = (1..=3).map(|id| r.short(id, &keyed(&format!("conversation {id}"), CachePriority::Normal, 3_600)).slot).collect();
    r.wait(120);
    // One slot is left for two agents that call in turns.
    let mut agents = [seq(10, 200), seq(11, 200)];
    let mut restored = vec![];
    for turn in 0..5 {
        for (i, prompt) in agents.iter_mut().enumerate() {
            r.wait(5);
            restored.push(r.turn(prompt, &seq(20 + i as u32, 10), &NONE).restored);
            prompt.extend(seq(30 + turn, 100));
        }
    }
    // Neither was there, then each took the slot of the other once; from then on both go on from what they had.
    assert_eq!(restored, [0, 0, 0, 0, 256, 256, 384, 384, 448, 448]);
    assert_eq!([1, 2, 3].map(|id| r.holds(id)), [false, true, true], "one of the three gave way");
    // An agent that has not been heard of for a minute is one that waits, too, and goes before what is kept.
    r.wait(60);
    r.short(40, &NONE);
    r.short(41, &NONE);
    assert_eq!([10, 11].map(|id| r.holds(id)), [false, false]);
    // And whoever has its slot next is a conversation of its own that has lost nothing.
    for id in 42..46 {
        r.short(id, &NONE);
    }
    assert_eq!(mains[1..].iter().map(|&slot| r.kept(slot).is_some()).collect::<Vec<_>>(), [true, true]);
}

/// Sub-agents that end their work and are not heard of again have missed nothing, however lately they called: the
/// conversation that waits for them stays.
#[test]
fn sub_agents_that_come_and_go_do_not_push_out_what_is_kept() {
    let mut r = Rig::new(3, 64);
    r.short(1, &keyed("conversation", CachePriority::Normal, 3_600));
    for id in 10..18 {
        // Two kinds of them, by turns. When a kind comes again, the slots of all that began like it are gone, and it is new
        // all the same.
        let prompt = [seq(100 + id / 2 % 2, 70), seq(id, 200)].concat();
        r.turn(&prompt, &seq(id + 10, 10), &NONE);
        r.wait(1);
        let ran = r.turn(&[prompt, seq(id + 20, 100)].concat(), &seq(id + 10, 10), &NONE);
        assert_eq!(ran.restored, floor64(ran.prompt - 100), "sub-agent {id}");
    }
    assert!(r.holds(1));
}

/// With a high priority the client says that the conversation matters more than whoever is at work.
#[test]
fn a_high_priority_goes_after_agents_at_work() {
    for (priority, stays) in [(CachePriority::Normal, false), (HIGH, true)] {
        let mut r = Rig::new(3, 64);
        r.short(1, &keyed("conversation", priority, 3_600));
        r.wait(120);
        for turn in 0..3 {
            for id in 10..13 {
                r.turn(&seq(id, 200 + 100 * turn), &seq(id + 10, 10), &NONE);
            }
        }
        assert_eq!(r.holds(1), stays, "{priority:?}");
    }
}

/// A pool of one slot and a RAM tier of `frames` strips: every conversation pushes the one before it out of the slot.
fn tiered(frames: u64) -> Rig {
    // A frame holds the KV rows of 64 tokens and their ids; a GDP state of 256 B takes one.
    let frame = 64 * (72 + 20) + 4 * 64;
    Rig::of(PoolConfig { slots: 1, capacity_tokens: 4_096, checkpoint_budget: 16 * RB, turn_keep: 8 }, RetentionLimits::default(), frames * frame)
}

#[test]
fn the_ram_tier_gives_up_what_has_no_hint_before_what_is_kept() {
    for kept in [false, true] {
        let mut r = tiered(24);
        let main = if kept { keyed("main", HIGH, 600) } else { NONE };
        r.turn(&seq(1, 400), &seq(2, 60), &main);
        // Sub-agents after it, each longer than the conversation: by worth alone they are kept and it goes.
        for sub in 10..14 {
            r.wait(1);
            r.turn(&seq(sub, 500), &seq(sub + 50, 60), &NONE);
        }
        let tier = r.p.stats().tier;
        assert!(tier.evicted > 0, "the tier had to choose: {tier:?}");
        let held = |r: &Rig, id: u32| r.p.ram_tier_prefixes(false).iter().any(|p| p[0] == id * 1_000_000);
        assert_eq!(held(&r, 1), kept, "{:?}", r.p.stats().tier);
        // The conversation goes on from the tier, or from nothing.
        let next = [seq(1, 400), seq(2, 60), seq(3, 40)].concat();
        let ran = r.turn(&next, &seq(4, 20), &main);
        assert_eq!(ran.restored, if kept { 448 } else { 0 });
        r.p.tier.as_ref().unwrap().check(&r.p.tree);
    }
}

#[test]
fn in_the_ram_tier_a_hint_that_has_run_out_counts_for_nothing() {
    let mut r = tiered(24);
    r.turn(&seq(1, 400), &seq(2, 60), &keyed("main", HIGH, 60));
    let held = |r: &Rig, id: u32| r.p.ram_tier_prefixes(false).iter().any(|p| p[0] == id * 1_000_000);
    r.turn(&seq(10, 500), &seq(60, 60), &NONE);
    r.turn(&seq(11, 500), &seq(61, 60), &NONE);
    r.turn(&seq(12, 500), &seq(62, 60), &NONE);
    assert!(held(&r, 1), "kept while its minute runs");
    r.wait(61);
    // Now it is worth what its tokens are worth, which is less than the longer ones that came after it.
    r.turn(&seq(13, 500), &seq(63, 60), &NONE);
    r.turn(&seq(14, 500), &seq(64, 60), &NONE);
    assert!(!held(&r, 1), "{:?}", r.p.stats().tier);
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

#[test]
fn one_group_holds_no_more_than_half_of_the_ram_tier_by_its_hints() {
    let mut r = tiered(40);
    // One key brings conversation after conversation, each of nine frames with its state.
    for id in 1..=4 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &keyed("greedy", HIGH, 3_600));
    }
    // And then somebody without a hint, three times: they find room, at the cost of what was beyond the share.
    for id in 20..23 {
        r.turn(&seq(id, 500), &seq(id + 50, 20), &NONE);
    }
    r.turn(&seq(30, 100), &seq(31, 20), &NONE);
    let mut held: Vec<u32> = r.p.ram_tier_prefixes(false).iter().map(|p| p[0] / 1_000_000).collect();
    held.dedup();
    // Had all four kept their hints, nobody else would have found room beside them.
    assert!(held.contains(&4) && !held.contains(&1) && !held.contains(&2), "its share is what it used last: {held:?}");
    assert!(held.iter().filter(|&&id| id >= 20).count() >= 2, "the others are there: {held:?}");
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

/// A pool that is never told a hint and one that is told hints that ask for nothing do the same, request by
/// request: the same slots, the same restore points, the same checkpoints, the same counters.
#[test]
fn hints_that_ask_for_nothing_change_nothing() {
    let cfg = PoolConfig { slots: 3, capacity_tokens: 8_192, checkpoint_budget: 9 * RB, turn_keep: 4 };
    let frame = 64 * (72 + 20) + 4 * 64;
    let mut plain = Rig::of(cfg, RetentionLimits::default(), 48 * frame);
    let mut told = Rig::of(cfg, RetentionLimits::default(), 48 * frame);
    // And one whose hints do ask, in a pool that grants none.
    let mut off = Rig::of(cfg, RetentionLimits { max_ttl: Duration::ZERO, ..RetentionLimits::default() }, 48 * frame);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut conversations: Vec<Vec<u32>> = (0..7).map(|id| [seq(99, 64 * (id as usize % 3)), seq(id + 1, 90)].concat()).collect();
    for step in 0..400 {
        let c = next(7) as usize;
        if conversations[c].len() > 6_000 {
            conversations[c].truncate(150);
        }
        // Mostly the next turn; sometimes a look back into the conversation.
        let cut = if next(5) == 0 { conversations[c].len() / 2 } else { conversations[c].len() };
        let prompt = [&conversations[c][..cut], &seq(1_000 + step, 1 + next(120) as usize)].concat();
        let answer = seq(2_000 + step, 1 + next(150) as usize);
        let hints = [NONE, keyed("a key and nothing else", CachePriority::Normal, 0), hint(HIGH, 600)];
        let ran = [&mut plain, &mut told, &mut off].into_iter().zip(&hints).map(|(r, hint)| r.turn(&prompt, &answer, hint)).collect::<Vec<_>>();
        assert!(ran[0] == ran[1] && ran[0] == ran[2], "step {step}: {ran:?}");
        conversations[c] = [prompt, answer].concat();
        plain.wait(1);
        told.wait(7);
    }
    let seen = |r: &Rig| {
        let slots = r.p.stats().slots;
        let checkpoints: Vec<Vec<(Position, CheckpointKind)>> = (0..slots).map(|s| r.p.checkpoints(s).iter().map(|c| (c.0, c.1)).collect()).collect();
        ((0..slots).map(|s| r.p.history(s)).collect::<Vec<_>>(), checkpoints, r.p.stats(), r.p.ram_tier_prefixes(false))
    };
    assert_eq!(seen(&plain), seen(&told));
    assert_eq!(seen(&plain), seen(&off));
    let stats = plain.p.stats();
    assert!(
        stats.slots_evicted > 20 && stats.checkpoints_evicted > 20 && stats.tier.evicted > 5 && stats.tier.restores > 5,
        "the run met every kind of eviction: {stats:?}"
    );
}

/// What an agent does to a pool, replayed with and without hints: one conversation that calls a tool at the end
/// of every turn and comes back when the tool has answered, and sub-agents that run and end while it waits.
struct Replay {
    /// Slots of the pool.
    slots: u32,
    /// Sub-agents per wait, how many of them run at a time, and the turns each takes.
    sub_agents: u32,
    at_a_time: usize,
    sub_turns: u32,
    /// Whether the sub-agents begin with the conversation's instructions.
    shared_instructions: bool,
}

/// What the conversation found in the cache, over the turns after its first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Found {
    turns: u32,
    prompt_tokens: u64,
    restored_tokens: u64,
    /// Turns that resumed within 64 tokens of the end of what the conversation had before.
    hits: u32,
}

impl Found {
    fn again(&self) -> u64 {
        self.prompt_tokens - self.restored_tokens
    }
}

impl Replay {
    fn run(&self, main: &CacheRetention, sub: &CacheRetention) -> Found {
        let cfg = PoolConfig { slots: self.slots, capacity_tokens: 32_768, checkpoint_budget: 512 * RB, turn_keep: 8 };
        let mut r = Rig::of(cfg, RetentionLimits::default(), 0);
        let instructions = seq(1, 1_200);
        let mut conversation = [instructions.clone(), seq(2, 2_800)].concat();
        let mut found = Found { turns: 0, prompt_tokens: 0, restored_tokens: 0, hits: 0 };
        let mut stream = 100;
        let mut fresh = |n: usize| {
            stream += 1;
            seq(stream, n)
        };
        for turn in 0..8 {
            // The conversation's turn ends with a tool call.
            let call = fresh(120);
            let had = conversation.len() as Position;
            let ran = r.turn(&conversation, &call, main);
            if turn > 0 {
                found.turns += 1;
                found.prompt_tokens += ran.prompt;
                found.restored_tokens += ran.restored;
                // Its last turn left it resumable up to the grid position before the end of its answer.
                found.hits += (ran.restored + 64 + 700 >= had) as u32;
            }
            conversation.extend(call);
            // The tool runs: sub-agents, some of them side by side, each with a prompt of its own.
            let mut waiting: Vec<Vec<u32>> =
                (0..self.sub_agents).map(|_| if self.shared_instructions { [instructions.clone(), fresh(600)].concat() } else { fresh(1_800) }).collect();
            while !waiting.is_empty() {
                let batch: Vec<Vec<u32>> = waiting.drain(..self.at_a_time.min(waiting.len())).collect();
                let mut running: Vec<Vec<u32>> = batch;
                for _ in 0..self.sub_turns {
                    r.wait(2);
                    let leases: Vec<SlotLease> = running.iter().map(|prompt| r.open(prompt, sub).0).collect();
                    for (lease, prompt) in leases.into_iter().zip(running.iter_mut()) {
                        let answer = fresh(150);
                        r.close(lease, prompt, &answer);
                        prompt.extend(answer);
                        prompt.extend(fresh(200));
                    }
                }
            }
            r.wait(1);
            // The tool's answer goes into the conversation.
            conversation.extend(fresh(700));
        }
        found
    }
}

/// Run it with `--nocapture` for the table.
#[test]
fn an_agents_conversation_is_resumed_instead_of_read_again() {
    let high = keyed("main", HIGH, 600);
    let cases = [
        ("8 slots, 10 sub-agents a wait, 4 at a time", Replay { slots: 8, sub_agents: 10, at_a_time: 4, sub_turns: 2, shared_instructions: false }),
        ("8 slots, 10 sub-agents with the same instructions", Replay { slots: 8, sub_agents: 10, at_a_time: 4, sub_turns: 2, shared_instructions: true }),
        ("4 slots, 6 sub-agents a wait, 3 at a time", Replay { slots: 4, sub_agents: 6, at_a_time: 3, sub_turns: 2, shared_instructions: false }),
        ("8 slots, 5 sub-agents a wait: fewer than the slots", Replay { slots: 8, sub_agents: 5, at_a_time: 4, sub_turns: 2, shared_instructions: false }),
    ];
    println!("{:<52} {:>24} {:>24} {:>24}", "replay", "no hints", "main high, 600 s", "and sub-agents low");
    for (name, replay) in &cases {
        let before = replay.run(&NONE, &NONE);
        let after = replay.run(&high, &NONE);
        let low = replay.run(&high, &hint(LOW, 600));
        let cell = |f: &Found| format!("{}/{} hits, {} again", f.hits, f.turns, f.again());
        println!("{:<52} {:>24} {:>24} {:>24}", name, cell(&before), cell(&after), cell(&low));
        println!("{:<52} {:>23.1}% {:>23.1}% {:>23.1}%", "  prompt tokens found in the cache", pct(&before), pct(&after), pct(&low));
        assert_eq!((before.turns, before.prompt_tokens), (after.turns, after.prompt_tokens), "the same prompts");
        // With the hint every turn goes on from where the last one ended: what is read again is the tool's
        // answer, the call before it, and less than a strip.
        assert_eq!(after.hits, after.turns, "{name}: {after:?}");
        assert!(after.again() <= after.turns as u64 * (700 + 120 + 64), "{name}: {after:?}");
        assert!(after.again() <= before.again(), "{name}: {before:?} → {after:?}");
        assert_eq!(low, after, "{name}: the conversation gains nothing more from what the sub-agents say of themselves");
    }
    // Where the sub-agents outnumber the slots, the conversation without a hint is read again from its first token, or
    // from the instructions it shares with them.
    let before = cases[0].1.run(&NONE, &NONE);
    assert_eq!((before.hits, before.restored_tokens), (0, 0), "{before:?}");
    let shared = cases[1].1.run(&NONE, &NONE);
    assert!(shared.hits == 0 && shared.restored_tokens <= 7 * 1_216, "{shared:?}");
}

/// A client omits the answer from each subsequent prompt and periodically shortens its history.
/// Compare all restore positions with separate slots, even after many other conversations.
#[test]
fn old_conversations_take_nothing_from_the_one_at_work() {
    let run = |records: u64, old: u32, pool: bool| {
        let cfg = PoolConfig { slots: 8, capacity_tokens: 65_536, checkpoint_budget: records * RB, turn_keep: 8 };
        let positions = u64::from(cfg.slots) * cfg.capacity_tokens;
        let mut r = if pool { Rig::shared(cfg, positions) } else { Rig::of(cfg, RetentionLimits::default(), 0) };
        for id in 0..old {
            r.turn(&seq(100 + id, 1_500), &seq(500 + id, 200), &NONE);
        }
        let published = r.p.stats().pages.published;
        let mut talk = seq(1, 20_000);
        let mut found = vec![];
        for turn in 0..16 {
            found.push(r.turn(&talk, &seq(1_000 + turn, 300), &NONE).restored);
            if turn % 6 == 5 {
                talk.truncate(10_000);
            }
            talk.extend(seq(1_100 + turn, 900));
            r.turn(&seq(1_200 + turn, 700), &seq(1_300 + turn, 100), &NONE);
        }
        (found, published)
    };
    // Each of these old conversations needs its prompt end and two tails. With eight slots the
    // allowances are 100, 35 and 0 records. Check every cell even when the first warm case fails.
    let (mut restores, mut counts) = (vec![], vec![]);
    for (records, most) in [(151, 33), (75, 11), (37, 0)] {
        for old in [0, 40, 80, 160] {
            let (own, separate) = run(records, old, false);
            let (shared, published) = run(records, old, true);
            assert_eq!(separate, 0);
            assert_eq!((own[0], own[1]), (0, 19_968));
            assert!(own[1..].iter().all(|&at| at > 8_000), "{own:?}");
            let expected = old.saturating_sub(8).min(most);
            if shared != own {
                restores.push((records, old, own, shared));
            }
            if published != expected {
                counts.push((records, old, expected, published));
            }
        }
    }
    assert!(restores.is_empty(), "(records, old, separate, shared) {restores:?}");
    assert!(counts.is_empty(), "(records, old, expected published, actual) {counts:?}");
}

/// The first conversation needs only 1024, 1088 and two tails out of seven records. With room for
/// exactly four it survives publication. Adding another costs one whole history.
#[test]
fn the_published_limit_counts_only_what_the_next_turn_needs() {
    let cfg = PoolConfig { slots: 1, capacity_tokens: 4_096, checkpoint_budget: 9 * RB, turn_keep: 8 };
    let prompt = seq(1, 1_100);
    // Without room for the deepest earlier anchor, even this one history is over the limit.
    let mut tight = Rig::shared(PoolConfig { checkpoint_budget: 8 * RB, ..cfg }, 65_536).anchors(256);
    tight.turn(&prompt, &seq(101, 200), &NONE);
    tight.short(2, &NONE);
    assert_eq!(tight.p.stats().pages.published, 0);
    for (first, second, keeps_first) in [(NONE, NONE, false), (hint(HIGH, 600), NONE, true), (NONE, hint(LOW, 600), true)] {
        let mut r = Rig::shared(cfg, 65_536).anchors(256);
        let a = r.turn(&prompt, &seq(101, 200), &first);
        assert_eq!(r.p.checkpoints(a.slot).len(), 7);
        r.short(2, &second);
        assert_eq!(r.p.stats().pages.published, 1);
        assert_eq!(r.p.beyond_slots(&prompt, 0, true), Some(1_088));
        r.short(3, &NONE);
        let pages = r.p.stats().pages;
        assert_eq!((pages.published, pages.evicted), (1, 1));
        assert_eq!(r.p.beyond_slots(&prompt, 0, true), keeps_first.then_some(1_088));
        assert_eq!(r.p.beyond_slots(&seq(2, 200), 0, true), (!keeps_first).then_some(192));
    }
}

/// Even when the budget leaves no room behind the slot, the source of a fork must live
/// until the new conversation has its checkpoint and its own end page.
#[test]
fn a_tiny_budget_trims_the_published_source_only_after_the_fork() {
    let cfg = PoolConfig { slots: 1, capacity_tokens: 4_096, checkpoint_budget: 4 * RB, turn_keep: 8 };
    let mut r = Rig::shared(cfg, 65_536);
    let prompt = seq(1, 1_025);
    r.turn(&prompt, &[42], &NONE);
    let edit = [&prompt[..960], &seq(2, 129)].concat();
    let (lease, ran) = r.open(&edit, &NONE);
    let s = r.p.stats();
    assert_eq!((ran.restored, s.forks, s.pages.copies), (960, 1, 1));
    // The slot has five of its sixteen pages, including the private end page of the fork.
    assert_eq!((s.pages.published, s.pages.shared, s.pages.reserved), (0, 0, 11));
    assert!(r.p.find(ran.slot, 960).is_some());
    assert!(r.p.records.iter().filter_map(|r| r.owner).all(|o| o.slot == ran.slot));
    r.close(lease, &edit, &[43]);
    assert_eq!(r.p.stats().pages.reserved, 0);
    assert_eq!(r.turn(&edit, &[44], &NONE).restored, 1_088);
}

/// A running request keeps its checkpoints and reserved pages as the other slot changes hands.
#[test]
fn trimming_publications_leaves_a_live_slots_reservation_alone() {
    let cfg = PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 12 * RB, turn_keep: 8 };
    let mut r = Rig::shared(cfg, 65_536);
    let prompt = seq(1, 1_025);
    let (lease, ran) = r.open(&prompt, &NONE);
    let before = r.p.checkpoints(ran.slot);
    let reserved = r.p.stats().pages.reserved;
    assert!(!before.is_empty() && reserved > 0);
    for id in 2..=4 {
        r.short(id, &NONE);
    }
    let s = r.p.stats();
    assert_eq!((s.slots_leased, s.pages.published, s.pages.evicted, s.pages.reserved), (1, 1, 1, reserved));
    assert_eq!(r.p.checkpoints(ran.slot), before);
    r.close(lease, &prompt, &[42]);
    assert_eq!(r.turn(&prompt, &[43], &NONE).restored, 1_024);
}

fn pct(f: &Found) -> f64 {
    100.0 * f.restored_tokens as f64 / f.prompt_tokens as f64
}

/// A client leaves while its prompt is still in the queue of the prefill, or before a row of it was committed. There
/// is nothing in its slot to resume from, so its hint keeps nothing: the next request has that slot, and not that of
/// a conversation.
#[test]
fn a_client_that_leaves_before_anything_was_computed_keeps_no_slot() {
    for hinted in [NONE, hint(CachePriority::Normal, 3_600), hint(HIGH, 3_600)] {
        let mut r = Rig::new(2, 64);
        let first = r.short(1, &NONE);
        let lease = r.p.acquire_for(&seq(2, 200), CachePolicy::UseAndStore, true, &mut r.b).unwrap();
        if hinted.asks() {
            r.p.retain(&lease, &hinted);
        }
        let left = lease.slot;
        assert_ne!(left, first.slot);
        r.p.release(lease, Outcome::Cancelled);
        assert_eq!((r.p.history(left).len(), r.kept(left)), (0, None), "{hinted:?}");
        assert_eq!(r.short(3, &NONE).slot, left, "{hinted:?}: the empty slot goes before the conversation");
        assert!(r.holds(1), "{hinted:?}");
    }
}

/// A request that reads the cache and stores nothing leaves no checkpoint after a cold start, whatever it asks for.
#[test]
fn a_request_that_stored_nothing_keeps_no_slot() {
    for hinted in [NONE, hint(HIGH, 3_600)] {
        let mut r = Rig::new(2, 64);
        let first = r.short(1, &NONE);
        let prompt = seq(2, 200);
        let (lease, ran) = r.open_with(&prompt, &hinted, CachePolicy::UseOnly).unwrap();
        assert_ne!(ran.slot, first.slot);
        r.close(lease, &prompt, &seq(3, 10));
        assert!(r.p.checkpoints(ran.slot).is_empty());
        assert_eq!(r.kept(ran.slot), None, "{hinted:?}");
        assert_eq!(r.short(4, &NONE).slot, ran.slot, "{hinted:?}");
        assert!(r.holds(1), "{hinted:?}");
    }
}

/// The hints that live on the restore points of the RAM tier, by the stream of the conversation and the position.
fn tier_hints(r: &Rig) -> Vec<(u32, usize, Option<CachePriority>)> {
    let points = r.p.tree.restore_points().map(|n| (r.p.tree.prefix(n), r.p.tree[n].point.as_ref().and_then(|p| p.kept)));
    let mut hints: Vec<_> = points.map(|(prefix, kept)| (prefix[0] / 1_000_000, prefix.len(), kept.map(|k| k.priority))).collect();
    hints.sort_unstable();
    hints
}

/// A restore point that only higher ones could make room for comes into the RAM tier without its hint. Then nobody
/// else of the group loses one for it.
#[test]
fn a_newcomer_that_gets_no_share_of_the_ram_tier_takes_nobody_elses() {
    let normal = keyed("agent", CachePriority::Normal, 3_600);
    // Half of the tier is twelve frames: the small one has 3, the higher one 8, and the newcomer would need 8.
    let mut r = tiered(24);
    r.turn(&seq(1, 129), &seq(51, 1), &normal);
    r.turn(&seq(2, 449), &seq(52, 1), &keyed("agent", HIGH, 3_600));
    r.turn(&seq(3, 449), &seq(53, 1), &normal);
    let before = tier_hints(&r);
    assert!(before.contains(&(1, 128, Some(CachePriority::Normal))) && before.contains(&(2, 448, Some(HIGH))), "{before:?}");
    // Now the third one leaves the slot.
    r.turn(&seq(4, 65), &seq(54, 1), &NONE);
    let after = tier_hints(&r);
    assert!(after.contains(&(3, 448, None)), "it is there, without a hint: {after:?}");
    assert!(after.contains(&(2, 448, Some(HIGH))), "{after:?}");
    assert!(after.contains(&(1, 128, Some(CachePriority::Normal))), "nothing was gained by taking this one's hint: {after:?}");
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

/// A conversation goes on from the RAM tier and leaves the slot again: the restore points it had there have their
/// hints renewed. They take no more of the share than they had.
#[test]
fn a_hint_that_is_renewed_in_the_ram_tier_is_not_counted_twice() {
    let normal = keyed("agent", CachePriority::Normal, 3_600);
    let mut r = tiered(24);
    r.turn(&seq(1, 129), &seq(51, 1), &normal);
    r.turn(&seq(2, 449), &seq(52, 1), &normal);
    r.turn(&seq(4, 65), &seq(54, 1), &NONE);
    let before = tier_hints(&r);
    assert!(before.contains(&(1, 128, Some(CachePriority::Normal))) && before.contains(&(2, 448, Some(CachePriority::Normal))), "{before:?}");
    r.wait(60);
    // The same prompt again: it resumes, and what it leaves is what is there already, with a hint that ends later.
    assert_eq!(r.turn(&seq(2, 449), &seq(52, 1), &normal).restored, 448);
    r.turn(&seq(5, 65), &seq(55, 1), &NONE);
    let after = tier_hints(&r);
    assert!(after.contains(&(2, 448, Some(CachePriority::Normal))), "{after:?}");
    assert!(after.contains(&(1, 128, Some(CachePriority::Normal))), "the share has room for both, as before: {after:?}");
    r.p.tier.as_ref().unwrap().check(&r.p.tree);
}

impl Rig {
    fn child(&mut self, prompt: &[u32], drafts: bool) -> Ran {
        let hint = keyed("agent", CachePriority::Normal, 0);
        let (lease, ran) = self.open_as(prompt, &hint, CachePolicy::UseAndStore, drafts, true).unwrap();
        self.close(lease, prompt, &[43]);
        ran
    }
}

#[test]
fn a_full_history_child_leaves_the_waiting_parent_in_its_slot() {
    for drafts in [false, true] {
        let mut r = Rig::new(2, 151);
        let parent = seq(1, 8_193);
        let main = keyed("agent", CachePriority::Normal, 300);
        let (lease, first) = r.open_as(&parent, &main, CachePolicy::UseAndStore, drafts, false).unwrap();
        r.close(lease, &parent, &[42]);
        let child = [parent.clone(), vec![42], seq(2, 128)].concat();
        let fork = r.child(&child, drafts);
        assert_ne!(fork.slot, first.slot);
        assert_eq!((r.kept(first.slot), r.kept(fork.slot)), (Some((CachePriority::Normal, 300)), None));
        r.turn(&seq(3, 321), &[44], &NONE);
        r.turn(&seq(4, 321), &[45], &NONE);
        let (lease, again) = r.open_as(&parent, &main, CachePolicy::UseAndStore, drafts, false).unwrap();
        r.close(lease, &parent, &[42]);
        assert_eq!((fork.restored, again.restored), (8_192, 8_192));
    }
}

/// A server that has run for a while has no free record any more: the slot that a child takes gives its own back.
#[test]
fn a_child_leaves_the_parent_in_its_slot_when_every_record_has_an_owner() {
    for pages in [false, true] {
        let cfg = PoolConfig { slots: 3, capacity_tokens: 4_096, checkpoint_budget: 6 * RB, turn_keep: 8 };
        let mut r = if pages { Rig::shared(cfg, 65_536) } else { Rig::of(cfg, RetentionLimits::default(), 0) };
        let main = keyed("agent", CachePriority::Normal, 300);
        let parent = seq(1, 1_025);
        let first = r.turn(&parent, &[42], &main);
        for id in 2..8 {
            r.turn(&seq(id, 700), &[43], &NONE);
        }
        assert!(r.p.records.iter().all(|r| r.owner.is_some()));
        let fork = r.child(&[parent.clone(), vec![42], seq(20, 128)].concat(), true);
        assert_ne!(fork.slot, first.slot);
        assert_eq!((fork.restored, r.turn(&parent, &[42], &main).restored), (1_024, 1_024));
    }
}

/// The same with slots that nobody has had: the record comes from a conversation that goes before the parent.
#[test]
fn a_child_in_an_empty_slot_takes_a_record_from_a_conversation_that_goes_before_its_parent() {
    for others in [NONE, hint(LOW, 0)] {
        let cfg = PoolConfig { slots: 8, capacity_tokens: 4_096, checkpoint_budget: 4 * RB, turn_keep: 8 };
        let mut r = Rig::of(cfg, RetentionLimits::default(), 0);
        let main = keyed("agent", CachePriority::Normal, 300);
        let parent = seq(1, 1_025);
        let first = r.turn(&parent, &[42], &main);
        for id in 2..6 {
            r.turn(&seq(id, 65), &[43], &others);
        }
        assert!(r.p.records.iter().all(|r| r.owner.is_some()) && r.p.slots.iter().any(|s| s.history.is_empty()));
        let fork = r.child(&[parent.clone(), vec![42], seq(20, 128)].concat(), true);
        assert_ne!(fork.slot, first.slot);
        assert_eq!((fork.restored, r.turn(&parent, &[42], &main).restored), (1_024, 1_024));
    }
}

/// The parent's next request may find as much in the slot of its child as in its own, and go on there. The state it leaves
/// behind is then an old copy of its conversation, which nothing keeps.
#[test]
fn a_parent_that_goes_on_in_the_slot_of_a_child_leaves_no_hint_behind() {
    let mut r = Rig::new(4, 64);
    let main = keyed("agent", CachePriority::Normal, 300);
    let parent = seq(1, 1_025);
    let first = r.turn(&parent, &[42], &main);
    let with = |id| [parent.clone(), vec![42], seq(id, 128)].concat();
    assert_ne!(r.child(&with(20), true).slot, first.slot);
    let next = r.turn(&with(21), &[43], &main);
    assert_eq!((next.restored, r.kept(next.slot)), (1_024, Some((CachePriority::Normal, 300))));
    assert_eq!(r.p.slots.iter().filter(|s| s.kept.is_some()).count(), 1);
}

/// A published conversation takes its records along. If the parent's is the only one that can go then, there is no fork.
#[test]
fn a_child_does_not_take_the_only_record_of_its_parent() {
    let cfg = PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 4 * RB, turn_keep: 8 };
    let mut r = Rig::shared(cfg, 65_536);
    let main = keyed("agent", CachePriority::Normal, 300);
    let parent = seq(1, 1_025);
    let first = r.turn(&parent, &seq(7, 201), &main);
    r.turn(&seq(2, 65), &[43], &NONE);
    assert!(r.p.records.iter().all(|r| r.owner.is_some()));
    let child = r.child(&[parent.clone(), seq(20, 100)].concat(), true);
    assert_eq!((child.slot, child.restored), (first.slot, 1_024));
    assert_eq!(r.turn(&parent, &[42], &main).restored, 1_024);
}

/// The pages of a pool that is in use are all named by somebody: those of a conversation that goes before the parent are as
/// good as free.
#[test]
fn a_child_takes_the_pages_of_a_conversation_that_goes_before_its_parent() {
    let cfg = PoolConfig { slots: 3, capacity_tokens: 4_096, checkpoint_budget: 64 * RB, turn_keep: 8 };
    let mut r = Rig::shared(cfg, 21 * PAGE);
    let main = keyed("agent", CachePriority::Normal, 300);
    let parent = seq(1, 1_025);
    let first = r.turn(&parent, &[42], &main);
    r.turn(&seq(2, 1_700), &[43], &NONE);
    // 16 pages for the child, 4 of them the parent's: 9 are free.
    assert_eq!(r.p.stats().pages.free, 9);
    let fork = r.child(&[parent.clone(), vec![42], seq(20, 128)].concat(), true);
    assert_ne!(fork.slot, first.slot);
    assert_eq!((fork.restored, r.p.stats().pages.evicted), (1_024, 1));
    assert_eq!(r.turn(&parent, &[42], &main).restored, 1_024);
}

#[test]
fn a_child_edit_leaves_later_checkpoints_for_the_parent() {
    let main = keyed("agent", HIGH, 300);
    let parent = [seq(1, 4_097), vec![42], seq(2, 12_287)].concat();
    let edit = [&parent[..8_193], &seq(3, 128)].concat();
    for pages in [None, Some(KvPoolConfig::of(65_536))] {
        for child in [false, true] {
            let cfg = PoolConfig { capacity_tokens: 65_536, slots: 2, checkpoint_budget: 151 * RB, turn_keep: 8 };
            let mut r = Rig::of(cfg, RetentionLimits::default(), 0);
            if let Some(pool) = pages {
                r.p = HostStatePool::shared(geom(), cfg, pool, &mut r.b).unwrap();
            }
            r.turn(&parent[..4_097], &[42], &main);
            let first = r.turn(&parent, &[43], &main);
            let fork = if child { r.child(&edit, true) } else { r.turn(&edit, &[44], &NONE) };
            assert_eq!((fork.restored, first.slot != fork.slot), (8_192, child));
            assert_eq!(r.turn(&parent, &[43], &main).restored, if child { 16_384 } else { 8_192 });
        }
    }
}

#[test]
fn a_child_does_not_need_an_extra_slot_or_pages() {
    for (slots, priority, wait, disabled) in [(1, HIGH, 0, false), (2, LOW, 0, false), (2, HIGH, 300, false), (2, HIGH, 0, true)] {
        let mut r = Rig::new(slots, 64);
        if disabled {
            r.p = r.p.with_retention(RetentionLimits { max_ttl: Duration::ZERO, ..Default::default() });
        }
        let first = r.turn(&seq(1, 321), &[42], &hint(priority, 300));
        r.wait(wait);
        let child = r.child(&seq(1, 400), true);
        assert_eq!((child.slot, child.restored), (first.slot, 320));
    }
    let mut r = Rig::new(2, 64);
    let cfg = PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 64 * RB, turn_keep: 8 };
    // A copy of the partial page would take the last page needed for the reservation.
    r.p = HostStatePool::shared(geom(), cfg, KvPoolConfig::of(4_096), &mut r.b).unwrap();
    let first = r.turn(&seq(1, 321), &[42], &hint(HIGH, 300));
    assert!(r.kept(first.slot).is_some());
    let child = r.child(&seq(1, 400), true);
    assert_eq!((child.slot, child.restored), (first.slot, 320));
    assert_eq!(r.p.stats().pages.evicted, 0);
}

#[test]
fn a_deeper_ram_hit_can_go_to_another_slot_too() {
    let cfg = PoolConfig { slots: 2, capacity_tokens: 4_096, checkpoint_budget: 64 * RB, turn_keep: 8 };
    let mut r = Rig::of(cfg, RetentionLimits::default(), 1 << 20);
    r.turn(&seq(1, 321), &[42], &NONE);
    r.turn(&seq(1, 769), &[42], &NONE);
    let parent = r.turn(&seq(1, 449), &[42], &hint(HIGH, 300));
    let child = r.child(&seq(1, 800), true);
    assert_eq!(child.restored, 768);
    assert_ne!(child.slot, parent.slot);
    assert!(r.kept(parent.slot).is_some());
}

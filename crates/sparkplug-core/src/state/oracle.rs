//! The prefix cache in RAM against an oracle that tries everything (ADR-006).
//!
//! Random conversations run through a pool the way the engine runs them, several at a time, on random
//! geometries and with budgets from "never full" to "not even one conversation". The model is a hash:
//! the KV rows of a position and the GDP state at it are functions of the tokens before it and of
//! nothing else. So for every byte a slot, a checkpoint or the RAM tier holds there is one right
//! value, known without the pool.
//!
//! The memory holds what an engine would leave in it, and more: rows and states of rejected drafts,
//! ring entries with nothing but factors in them (`SPK_GDP_FACTOR_COMMIT`), rows of a pass nobody
//! committed, rubbish all over a slot whose request faulted. Copied out, any of it is a wrong byte. Where there
//! are several KV layers, the last one is the drafter's, and a request that does not draft leaves rubbish in it.
//!
//! After every `acquire`:
//!
//! - the restore point is the longest prefix of the prompt that any slot or the RAM tier could resume,
//!   found by comparing the prompt with everything they hold, token by token — for a request that drafts,
//!   the longest one with the drafter's rows;
//! - every KV row, every indexer key and the GDP state the request starts from are byte for byte what
//!   a cold run computes;
//! - the same goes for everything else that is held: every slot's rows, every checkpoint, and every
//!   strip and state of the RAM tier, the drafter's rows as far as they are said to be there;
//! - what the RAM tier holds was once lost by a slot, and as long as it never had to give anything
//!   up, it holds everything the slots lost;
//! - tree, frames, counters and budget are right, counted from scratch.
//!
//! In half of the histories some requests compute wrong values from some point on, until the engine finds
//! out and ends them as [`Outcome::Faulted`]. Others may copy from them meanwhile. So of every wrong byte
//! the pool holds it has to know that one of those had part in it, and after the last of them has faulted
//! nobody resumes from a wrong byte.
//!
//! A second round of histories runs in shared pools of pages (ADR-017), from hardly one conversation to more than
//! all slots can fill. There a conversation that lost its slot may still be there without one, and a request may
//! have to wait for its pages or end for want of one. Then it has to be true that there are none, and nothing may
//! have changed. After every call each page is free or named, as often as its count says; and a request writes, by
//! its page table, only into pages that nobody else names.
//!
//! `SPARKPLUG_TREE_HISTORIES` sets the number of histories, `SPARKPLUG_TREE_SEED` the first one.
use std::collections::{HashMap, HashSet};

use super::*;
use crate::reference::ReferenceBackend;

/// What a ring entry holds that is not a state.
const FACTORS: u8 = 0xF5;
/// What a faulted request leaves, and what nobody has committed.
const RUBBISH: u8 = 0xBB;

const CAPACITY: u64 = 1024;

pub(super) struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n.max(1)
    }

    pub fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    pub fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

pub(super) fn mix(mut h: u64) -> u64 {
    h = (h ^ h >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ h >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ h >> 31
}

/// The tokens of a prefix, and how many of them have the drafter's rows.
type Prefix = (Vec<TokenId>, Position);

/// The model: what is left of a prefix is a hash of its tokens, spread over the bytes it takes.
#[derive(Clone, Copy)]
struct Model(StateGeometry);

impl Model {
    /// One hash for every prefix of `tokens`, from the empty one on.
    fn prefixes(tokens: &[TokenId]) -> Vec<u64> {
        let mut h = 0x5EED;
        std::iter::once(h).chain(tokens.iter().map(|&t| (h = mix(h ^ (t as u64 + 1)), h).1)).collect()
    }

    fn spread(out: &mut Vec<u8>, h: u64, what: u64, bytes: usize) {
        let end = out.len() + bytes;
        for i in 0..bytes.div_ceil(8) as u64 {
            out.extend_from_slice(&mix(h ^ what << 32 ^ i).to_le_bytes());
        }
        out.truncate(end);
    }

    /// KV rows (`part` 0) or indexer keys (1) of the positions after `from` in one layer, given the
    /// hash of every prefix.
    fn rows(&self, prefixes: &[u64], from: usize, layer: usize, part: usize) -> Vec<u8> {
        let width = [self.0.kv_row_bytes, self.0.index_key_bytes][part] as usize;
        let mut out = Vec::with_capacity((prefixes.len() - from) * width + 8);
        for &h in &prefixes[from + 1..] {
            Self::spread(&mut out, h, 2 + 2 * layer as u64 + part as u64, width);
        }
        out
    }

    /// Bytes of a KV row (0) or an indexer key (1) of one position.
    fn width(&self, part: usize) -> u64 {
        [self.0.kv_row_bytes, self.0.index_key_bytes][part] as u64
    }

    fn is_drafters(&self, layer: usize) -> bool {
        layer > 0 && layer + 1 == self.0.kv_layers as usize
    }

    /// The hashes of the prefixes that have their rows in a layer, if the drafter has the first `drafted`.
    fn there<'a>(&self, prefixes: &'a [u64], drafted: Position, layer: usize) -> &'a [u64] {
        let all = prefixes.len() - 1;
        &prefixes[..=if self.is_drafters(layer) { all.min(drafted as usize) } else { all }]
    }

    /// The GDP state after `tokens`: zeros after none.
    fn state(&self, tokens: &[TokenId]) -> Vec<u8> {
        let bytes = self.0.recurrent_bytes as usize;
        if tokens.is_empty() {
            return vec![0; bytes];
        }
        let mut out = Vec::with_capacity(bytes + 8);
        Self::spread(&mut out, *Self::prefixes(tokens).last().unwrap(), 1, bytes);
        out
    }
}

/// A request between `acquire` and `release`.
struct Request {
    lease: SlotLease,
    prompt: Vec<TokenId>,
    stores: bool,
    drafts: bool,
    /// What is committed.
    text: Vec<TokenId>,
    /// The ring entry with the state after `text`.
    base: u32,
    /// The token the next step is fed.
    next: TokenId,
    steps: u64,
    /// What it computes is wrong from here on. It ends as [`Outcome::Faulted`], however it ends.
    wrong: bool,
}

/// What the histories covered, so that a test that proves nothing fails.
#[derive(Default, Debug)]
struct Covered {
    requests: u64,
    from_slots: u64,
    from_tier: u64,
    /// From the RAM tier into the slot of the same conversation.
    into_own_slot: u64,
    /// From the RAM tier, off the grid.
    at_prompt_end: u64,
    /// Requests that would have resumed further, had there been the drafter's rows.
    held_back: u64,
    evicted: u64,
    refused: u64,
    never_full: u64,
    refused_states: u64,
    /// Requests that resumed from wrong bytes: whoever computed them had not faulted yet.
    resumed_wrong: u64,
    /// Slots of running requests that nobody else resumed from any more, after another's fault.
    doubted: u64,
    /// Restore points of the RAM tier that went with a fault.
    emptied: u64,
    /// Of a shared pool: requests that did not get their pages, answers that ended for want of one, conversations
    /// that were taken up again without having had a slot, pages copied, and conversations given up.
    waited: u64,
    starved: u64,
    from_published: u64,
    copies: u64,
    given_up: u64,
    bytes: u64,
}

struct World {
    seed: u64,
    rng: Rng,
    b: ReferenceBackend,
    p: HostStatePool,
    model: Model,
    max_rows: u32,
    /// Decode steps of a request, at most.
    most_steps: u64,
    /// Whether draft rows leave factors in the ring.
    factors: bool,
    /// Whether requests go wrong.
    faulty: bool,
    running: Vec<Request>,
    /// Everything ever said: prompts are made from it.
    texts: Vec<Vec<TokenId>>,
    prompts: Vec<Vec<TokenId>>,
    /// Every restore point a slot has lost, and how much of it the RAM tier got the drafter's rows of.
    lost: HashMap<Vec<TokenId>, Position>,
    /// In a shared pool, all that was there and may have been lost: more than `lost`.
    gone: HashSet<Vec<TokenId>>,
    /// Stores the pool had to refuse.
    refused_states: u64,
    covered: Covered,
}

/// What a slot holds that a request could resume from.
struct Holds {
    history: Vec<TokenId>,
    points: Vec<(Position, u8)>,
    stored: Position,
    drafted: Position,
}

impl World {
    fn new(seed: u64, shared: bool) -> World {
        let mut rng = Rng(mix(seed));
        let kv_layers = 1 + rng.below(3) as u16;
        let (row, key) = (rng.pick(&[8, 12, 24]), rng.pick(&[0, 4, 8]));
        let strip = 64 * kv_layers as u64 * (row + key) as u64;
        // None, less than a frame, a few frames and not a whole number of them.
        let recurrent_bytes = rng.pick(&[0, 40, strip, 2 * strip + 24, 5 * strip - 8]);
        let g = StateGeometry { kv_layers, kv_row_bytes: row, index_key_bytes: key, recurrent_bytes, checkpoint_grid: 64, ring_entries: 4 };
        let cfg = PoolConfig {
            slots: 1 + rng.below(4) as u32,
            capacity_tokens: CAPACITY,
            checkpoint_budget: rng.pick(&[4, 6, 12, 64]) * recurrent_bytes,
            turn_keep: 1 + rng.below(6) as u32,
        };
        let mut b = ReferenceBackend::new();
        let least = 1 + recurrent_bytes.div_ceil(strip);
        let frames = match rng.below(8) {
            0 => 0,
            1 => least,
            // Less than one long conversation.
            2 | 3 => least + rng.below(10),
            4 => least + rng.below(4 * least),
            5 | 6 => 4 * least + rng.below(12 * least),
            _ => 4_000 * least,
        };
        let p = if shared {
            let most = cfg.slots as u64 * CAPACITY / PAGE;
            let pages = rng.pick(&[2, 3, 1 + most / 2, most, 2 * most + 1]);
            let pool = KvPoolConfig { positions: pages * PAGE, published: rng.pick(&[0, 1, 3, u32::MAX]), quantum: rng.pick(&[0, 1, 16]) };
            HostStatePool::shared(g, cfg, pool, &mut b)
        } else {
            HostStatePool::new(g, cfg, &mut b)
        };
        let p = p.unwrap().with_policy(rng.pick(&[0, 64, 128, 256]), rng.pick(&[0.0, 0.2, 0.5, 1.0]));
        let p = p.with_ram_tier(frames * (strip + 256), &mut b).unwrap();
        let max_rows = rng.pick(&[50, 200, 1024]);
        // Most of the traffic is short answers: they bring more turns, and more to evict.
        let most_steps = rng.pick(&[2, 8, if shared { 200 } else { 60 }]);
        let factors = !rng.one_in(3);
        let faulty = rng.one_in(2);
        World {
            seed,
            rng,
            b,
            p,
            model: Model(g),
            max_rows,
            most_steps,
            factors,
            faulty,
            running: vec![],
            texts: vec![],
            prompts: vec![],
            lost: HashMap::new(),
            gone: HashSet::new(),
            refused_states: 0,
            covered: Covered::default(),
        }
    }

    // ---- traffic -------------------------------------------------------------------------------

    /// `n` tokens in blocks of a few kinds, so that prompts nobody derived from one another often
    /// begin alike too.
    fn words(&mut self, n: u64) -> Vec<TokenId> {
        let mut out: Vec<TokenId> = vec![];
        while (out.len() as u64) < n {
            let kind = self.rng.below(3) as u32;
            let len = if self.rng.one_in(3) { 1 + self.rng.below(90) } else { 64 };
            out.extend((0..len as u32).map(|i| 1000 * kind + i));
        }
        out.truncate(n as usize);
        out
    }

    fn prompt(&mut self) -> Vec<TokenId> {
        let known = |w: &mut World, of_prompts: bool| {
            let from = if of_prompts { &w.prompts } else { &w.texts };
            // The most recent ones more often than the rest.
            let n = from.len() as u64;
            let back = if w.rng.one_in(2) { w.rng.below(n.min(4)) } else { w.rng.below(n) };
            from[(n - 1 - back) as usize].clone()
        };
        let mut p = match self.rng.below(10) {
            _ if self.texts.is_empty() => vec![],
            // The next turn: all that was said, and a new message.
            0..=3 => known(self, false),
            // The same prompt again, or all of it but its last token: the state it was started from is
            // then one token too deep.
            4 | 5 => {
                let mut p = known(self, true);
                match self.rng.below(6) {
                    0 => p,
                    1 if p.len() > 1 => {
                        p.pop();
                        return p;
                    }
                    _ => return p,
                }
            }
            // Back to an earlier point of a conversation.
            6..=8 => {
                let mut p = known(self, false);
                let cut = if self.rng.one_in(2) { self.rng.below(p.len() as u64 + 1) } else { floor64(self.rng.below(p.len() as u64 + 64)) };
                p.truncate(cut as usize);
                p
            }
            _ => vec![],
        };
        if p.len() as u64 > CAPACITY - 300 {
            p.truncate(self.rng.below(400) as usize);
        }
        // A conversation often begins with a line or two.
        let most = if p.is_empty() { self.rng.pick(&[40, 420]) } else { 130 };
        let more = 1 + self.rng.below(most);
        p.extend(self.words(more));
        p
    }

    fn run(&mut self, steps: u64) {
        for _ in 0..steps {
            let idle = self.p.stats().slots - self.running.len() as u32;
            if self.running.is_empty() || idle > 0 && self.rng.one_in(4) {
                self.open();
            } else {
                let i = self.rng.below(self.running.len() as u64) as usize;
                self.advance(i);
            }
        }
        while !self.running.is_empty() {
            self.close(0, Outcome::Ok);
        }
        self.check_everything();
        let s = self.p.stats();
        assert_eq!(s.checkpoints_refused, self.refused_states, "the pool refuses what is no whole state, and nothing else");
        (self.covered.evicted, self.covered.refused) = (s.tier.evicted - self.covered.emptied, s.tier.refused);
        self.covered.never_full = (s.tier.budget_bytes > 0 && s.tier.evicted + s.tier.refused == 0) as u64;
        self.covered.refused_states = s.checkpoints_refused;
        (self.covered.copies, self.covered.given_up) = (s.pages.copies, s.pages.evicted);
    }

    /// Every page of a shared pool is free or named as often as its count says, conversations have the pages of
    /// their tokens, and running requests what they need besides.
    fn check_pages(&self) {
        let Some(kv) = &self.p.pages else { return };
        kv.pages.check();
        let mut promised = 0;
        for (i, s) in self.p.slots.iter().enumerate() {
            let slot = i as SlotId;
            let (len, reserved) = (kv.pages.slot_len(slot).unwrap(), kv.pages.slot_reserved(slot).unwrap());
            assert_eq!(len, s.history.len() as Position, "slot {i}: its pages end where its history does");
            assert!(s.leased || reserved == 0 && kv.pages.slot_pages(slot).unwrap() == SharedKv::pages_of(len), "slot {i} holds pages for nothing");
            promised += reserved;
            if s.leased {
                assert!(len % PAGE == 0 || !kv.pages.is_shared(slot, (len / PAGE) as u32).unwrap(), "slot {i}: others name the page it writes into");
                let table = self.b.mem().u32s(kv.table(slot), kv.pages.table_stride() as usize).unwrap();
                assert_eq!(table, kv.pages.page_table_row(slot).unwrap(), "slot {i}: what the kernels read");
            }
        }
        let s = self.p.stats().pages;
        assert_eq!((s.free + kv.pages.used_pages(), s.reserved), (s.total, promised));
        assert!(s.published as usize <= self.p.published && s.idle <= s.total - s.free, "{s:?}");
    }

    /// The pages a prompt lacks if everything idle is given up, counted from the page tables; 0 if it can start.
    fn lacks(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool) -> u32 {
        let found = if policy == CachePolicy::Bypass { Lookup::default() } else { self.p.lookup(prompt, drafts) };
        let from = match found.tier.filter(|hit| found.slot.is_none_or(|m| hit.at > m.restore)) {
            Some(hit) => self.p.own(hit, &found, drafts).map(|own| (own.slot, own.at)),
            None => found.slot.map(|m| (m.slot, m.restore)),
        };
        let kv = self.p.pages.as_ref().unwrap();
        let named = |slot: usize| kv.pages.page_table_slice(slot as SlotId).unwrap();
        let running: HashSet<u32> = (0..self.p.slots.len()).filter(|&i| self.p.slots[i].leased).flat_map(|i| named(i).iter().copied()).collect();
        // What it takes over costs a page only if a running request does not have it anyway.
        let taken = from.map_or(0, |(slot, at)| named(slot as usize)[..(at / PAGE) as usize].iter().filter(|p| running.contains(p)).count());
        let left = kv.pages.total_pages() - running.len() as u32 - kv.pages.reserved_pages();
        (self.p.pages_to_start(prompt.len() as Position) - taken as u32).saturating_sub(left)
    }

    /// Notes what was there `before` a request got its slot in a shared pool, and is nowhere now. The request goes on
    /// from `restored`: a restore point before its end may go because its turn is long past, and is not saved.
    fn note_gone(&mut self, before: &[Holds], restored: &[TokenId], sure: bool) {
        let now = self.holds();
        for was in before {
            let still =
                |at: Position| now.iter().any(|n| n.history.starts_with(&was.history[..at as usize]) && (!self.p.grid() || n.points.iter().any(|p| p.0 == at)));
            let ends: Vec<(Position, u8)> = if self.p.grid() { was.points.clone() } else { vec![(was.stored, TURN)] };
            // What the RAM tier is given first is the deepest of all that goes, whether another one has it too.
            let deepest = ends.iter().map(|p| p.0).filter(|&at| !restored.starts_with(&was.history[..at as usize])).max();
            let gone: Vec<_> = ends.into_iter().filter(|p| p.0 > 0 && !still(p.0)).collect();
            for (at, roles) in gone {
                let tokens = was.history[..at as usize].to_vec();
                self.gone.insert(tokens.clone());
                if sure && !restored.starts_with(&tokens) && (roles & (TURN | ANCHOR) != 0 || Some(at) == deepest) {
                    let drafted = if was.drafted < at { floor64(was.drafted) } else { at };
                    let most = self.lost.entry(tokens).or_default();
                    *most = drafted.max(*most);
                }
            }
            // One that is still there may have been lost all the same, where two had it.
            self.gone.extend(was.points.iter().map(|p| was.history[..p.0 as usize].to_vec()));
        }
    }

    // ---- the oracle ----------------------------------------------------------------------------

    fn read(&mut self, dev: Dev, bytes: usize) -> Vec<u8> {
        self.covered.bytes += bytes as u64;
        self.b.mem().read(dev, bytes).unwrap()
    }

    /// The first `bytes` bytes of a slot's KV rows (`part` 0) or indexer keys (1) in one layer, by position.
    fn read_rows(&mut self, slot: SlotId, layer: usize, part: usize, bytes: usize) -> Vec<u8> {
        self.covered.bytes += bytes as u64;
        let (rows, width) = (self.p.rows(slot), self.model.width(part));
        let read = |&(_, place, n): &(Position, Position, u64)| {
            let at = rows.arena.layers[layer][part].dev + place * width;
            self.b.mem().read(at, (n * width) as usize).unwrap()
        };
        let Some(positions) = (bytes as u64).checked_div(width) else { return vec![] };
        rows.runs(0, positions).iter().flat_map(read).collect()
    }

    /// Writes rows of a slot from position `from` on, as a kernel does: by the slot record, and through its page
    /// table if it names one.
    fn write_at(&mut self, slot: usize, layer: usize, part: usize, from: Position, rows: &[u8]) {
        let width = self.model.width(part);
        if width == 0 {
            return;
        }
        let view = self.p.slot_view(&self.running[slot].lease);
        let base = [view.kv_rows[layer], view.index_keys[layer]][part];
        for (row, at) in rows.chunks_exact(width as usize).zip(from..) {
            let place = match view.page_table {
                0 => at,
                table => self.b.mem().u32s(table + at / PAGE * 4, 1).unwrap()[0] as u64 * PAGE + at % PAGE,
            };
            self.b.write(base + place * width, row).unwrap();
        }
    }

    /// Where a request can write from position `from` on: anywhere in its arena, or in the pages it has to itself.
    fn may_write(&self, slot: SlotId, from: Position) -> Vec<(Position, u64)> {
        let Some(kv) = &self.p.pages else { return vec![(from, CAPACITY - from)] };
        let pages = kv.pages.page_table_slice(slot).unwrap();
        let own = pages.iter().zip(0..).filter(|(&page, _)| kv.pages.refcount(page) == 1);
        own.map(|(_, i)| (from.max(i * PAGE), (i + 1) * PAGE)).filter(|(at, end)| at < end).map(|(at, end)| (at, end - at)).collect()
    }

    fn holds(&self) -> Vec<Holds> {
        let points = |i: usize| self.p.owned(i as SlotId).map(|(_, o)| (o.at, o.roles)).collect();
        let of = |(i, s): (usize, &Slot)| match s.doubtful {
            // Another's fault is in it: nobody resumes from there.
            true => Holds { history: vec![], points: vec![], stored: 0, drafted: 0 },
            false => Holds { history: s.history.clone(), points: points(i), stored: s.stored, drafted: s.drafted },
        };
        self.p.slots.iter().enumerate().map(of).collect()
    }

    /// Whether one of `leases` is a request that computes wrong values.
    fn one_is_wrong(&self, leases: &[u64]) -> bool {
        self.running.iter().any(|r| r.wrong && leases.contains(&self.p.slots[r.lease.slot as usize].lease))
    }

    /// Whether the pool knows that `slot` may hold wrong bytes. Those of a request that has faulted since are nobody's
    /// to resume from any more.
    fn may_be_wrong(&self, slot: SlotId) -> bool {
        self.p.slots[slot as usize].doubtful || self.one_is_wrong(&self.p.computed_by(slot))
    }

    /// What request `r` leaves where `right` belongs.
    fn computed(&self, r: usize, mut right: Vec<u8>) -> Vec<u8> {
        if self.running[r].wrong {
            right.iter_mut().for_each(|b| *b = !*b);
        }
        right
    }

    /// Every restore point of the RAM tier, its bytes checked. Read off the tree, not looked up in it.
    fn tier_holds(&mut self) -> Vec<Prefix> {
        let Some(tier) = &self.p.tier else { return vec![] };
        let b = &self.b;
        let all = tier.contents(&self.p.tree, &|s| b.mem().read(s.dev, s.bytes as usize).unwrap());
        let may_be_wrong = self.one_is_wrong(&self.p.in_tier);
        for tier::Held { tokens, drafted, layers, state } in &all {
            let prefixes = Model::prefixes(tokens);
            for (l, parts) in layers.iter().enumerate() {
                for (part, bytes) in parts.iter().enumerate() {
                    let want = self.model.rows(self.model.there(&prefixes, *drafted, l), 0, l, part);
                    let right = bytes.starts_with(&want);
                    assert!(right || may_be_wrong, "RAM tier: layer {l}, part {part} of {} tokens", tokens.len());
                }
            }
            if self.p.grid() {
                assert!(*state == self.model.state(tokens) || may_be_wrong, "RAM tier: the state after {} tokens", tokens.len());
            }
        }
        all.into_iter().map(|held| (held.tokens, held.drafted)).collect()
    }

    /// The deepest position `prompt` can resume at, from a slot and from the RAM tier: every restore
    /// point of each, compared with the prompt token by token. If the request `drafts`, one with the drafter's
    /// rows.
    fn brute_force(&self, prompt: &[TokenId], drafts: bool, slots: &[Holds], tier: &[Prefix]) -> (Position, Position) {
        let fits = |tokens: &[TokenId], drafted: Position| -> usize {
            let limit = (prompt.len() - 1).min(if drafts { drafted as usize } else { usize::MAX });
            if self.p.grid() {
                return if tokens.len() <= limit && *tokens == prompt[..tokens.len()] { tokens.len() } else { 0 };
            }
            // Without GDP states every position is a restore point.
            (1..=tokens.len().min(limit)).rev().find(|&n| tokens[..n] == prompt[..n]).unwrap_or(0)
        };
        let of_slot = |s: &Holds| {
            if self.p.grid() {
                s.points.iter().map(|&(at, _)| fits(&s.history[..at as usize], s.drafted)).max().unwrap_or(0)
            } else {
                fits(&s.history, s.drafted)
            }
        };
        (slots.iter().map(of_slot).max().unwrap() as Position, tier.iter().map(|(t, drafted)| fits(t, *drafted)).max().unwrap_or(0) as Position)
    }

    /// Every row a slot has committed, every checkpoint, every strip of the RAM tier, every count.
    fn check_everything(&mut self) -> Vec<Prefix> {
        for slot in 0..self.p.slots.len() {
            for (_, o) in self.p.owned(slot as SlotId) {
                assert!(o.roles != 0 && (o.roles & BRANCH == 0 || o.roles & TURN != 0), "slot {slot}: the checkpoint at {} has the roles {}", o.at, o.roles);
            }
            let (history, drafted) = (self.p.slots[slot].history.clone(), self.p.slots[slot].drafted);
            assert!(drafted as usize <= history.len());
            let prefixes = Model::prefixes(&history);
            for l in 0..self.model.0.kv_layers as usize {
                for part in 0..2 {
                    let want = self.model.rows(self.model.there(&prefixes, drafted, l), 0, l, part);
                    let right = self.read_rows(slot as SlotId, l, part, want.len()) == want;
                    assert!(right || self.may_be_wrong(slot as SlotId), "slot {slot}: layer {l}, part {part} of {} tokens", history.len());
                }
            }
            for (at, _, dev) in self.p.checkpoints(slot as SlotId) {
                let want = self.model.state(&history[..at as usize]);
                let right = self.read(dev, want.len()) == want;
                assert!(right || self.may_be_wrong(slot as SlotId), "I7: slot {slot}, the checkpoint at {at} of {} tokens", history.len());
            }
        }
        assert!(self.p.slots.iter().all(|s| s.leased || !s.doubtful), "a slot nobody may resume from, and nobody has it");
        for r in &self.running {
            assert_eq!(self.p.history(r.lease.slot), r.text, "a running request keeps its slot to itself");
        }
        let histories: Vec<_> = self.p.slots.iter().map(|s| s.history.clone()).collect();
        self.p.tree.check(&histories);
        if let Some(tier) = &self.p.tier {
            tier.check(&self.p.tree);
        }
        self.check_pages();
        let held = self.tier_holds();
        let s = self.p.stats();
        assert!(s.checkpoints <= s.checkpoint_capacity, "{s:?}");
        if self.p.grid() {
            let shared = self.p.pages.is_some();
            assert!(held.iter().all(|(t, _)| self.lost.contains_key(t) || self.gone.contains(t)), "the RAM tier holds what no slot has lost");
            if shared && s.tier.evicted + s.tier.refused == 0 && self.p.tier.is_some() {
                let there = |(t, most): (&Vec<TokenId>, &Position)| held.iter().any(|(h, drafted)| h == t && drafted >= most);
                assert!(self.lost.iter().all(there), "the RAM tier never gave anything up, and something is missing");
            } else if s.tier.evicted + s.tier.refused == 0 && self.p.tier.is_some() {
                assert_eq!(held.len(), self.lost.len(), "the RAM tier never gave anything up, and something is missing");
                assert!(held.iter().all(|(t, drafted)| *drafted >= self.lost[t]), "the RAM tier lacks rows of the drafter that a slot had");
            }
        } else if s.tier.evicted + s.tier.refused == 0 && self.p.tier.is_some() {
            // Of a conversation longer than the whole tier, the part at its start that fits.
            let g = &self.model.0;
            let frame = 64 * (g.kv_layers as u64 * (g.kv_row_bytes + g.index_key_bytes) as u64 + 4);
            let frames = (s.tier.budget_bytes / frame) as usize;
            for t in self.lost.keys() {
                let t = if t.len().div_ceil(64) > frames { &t[..64 * frames] } else { t };
                assert!(held.iter().any(|(h, _)| h.starts_with(t)), "the RAM tier never gave anything up, and {} tokens are missing", t.len());
            }
        }
        held
    }

    /// Notes what the slots held before and do not hold now, by the rule of [`HostStatePool::save`].
    fn note_lost(&mut self, slot: SlotId, before: &Holds, keep: Position) {
        if self.p.grid() {
            let gone: Vec<_> = before.points.iter().filter(|p| p.0 > keep).collect();
            let deepest = gone.iter().map(|p| p.0).max();
            for (at, _) in gone.iter().filter(|p| p.1 & (TURN | ANCHOR) != 0 || Some(p.0) == deepest) {
                // The tier knows of whole strips, and of the last one, whether they have the drafter's rows.
                let drafted = if before.drafted < *at { floor64(before.drafted) } else { *at };
                let most = self.lost.entry(before.history[..*at as usize].to_vec()).or_default();
                *most = drafted.max(*most);
            }
        } else if before.stored > keep {
            self.lost.insert(before.history[..before.stored as usize].to_vec(), 0);
        }
        assert!(!self.running.iter().any(|r| r.lease.slot == slot), "slot {slot} is running");
    }

    // ---- the engine ----------------------------------------------------------------------------

    /// Restoring: the lease, held against the oracle.
    fn open(&mut self) {
        let prompt = self.prompt();
        let policy = match self.rng.below(12) {
            0 => CachePolicy::UseOnly,
            1 => CachePolicy::Bypass,
            _ => CachePolicy::UseAndStore,
        };
        let drafts = !self.rng.one_in(3);
        let held = self.check_everything();
        let before = self.holds();
        let (mut slots, mut tier) = self.brute_force(&prompt, drafts, &before, &held);
        if policy == CachePolicy::Bypass {
            (slots, tier) = (0, 0);
        } else {
            let any = self.brute_force(&prompt, false, &before, &held);
            self.covered.held_back += (any.0.max(any.1) > slots.max(tier)) as u64;
        }
        let was = self.p.stats();
        let lacks = if self.p.pages.is_some() { self.lacks(&prompt, policy, drafts) } else { 0 };
        let lease = match self.p.acquire_for(&prompt, policy, drafts, &mut self.b) {
            Err(StateError::NoPages { .. }) if lacks > 0 => {
                // It waits, and nobody notices.
                let same = |a: &Holds, b: &Holds| (&a.history, &a.points, a.stored, a.drafted) == (&b.history, &b.points, b.stored, b.drafted);
                assert!(before.iter().zip(&self.holds()).all(|(a, b)| same(a, b)), "seed {}: a refusal changed something", self.seed);
                assert_eq!(self.p.stats(), was, "seed {}", self.seed);
                assert!(!self.running.is_empty() || SharedKv::pages_of(prompt.len() as Position + 1) > was.pages.total, "seed {}: nobody runs", self.seed);
                self.covered.waited += 1;
                self.check_everything();
                return;
            }
            lease => lease.unwrap_or_else(|e| panic!("seed {}: {e:?} for {} tokens, {was:?}", self.seed, prompt.len())),
        };
        assert_eq!(lacks, 0, "seed {}: a request without its pages", self.seed);
        let what = format!("seed {}: {} tokens, {policy:?}, drafts: {drafts}, slots offer {slots}, the RAM tier {tier}", self.seed, prompt.len());

        // The longest prefix anybody has, and exactly the bytes of a cold run.
        let at = lease.restored_to;
        assert_eq!(at, slots.max(tier), "{what}: the restore point");
        assert!(at < prompt.len() as Position && at <= lease.shared_prefix && lease.shared_prefix <= prompt.len() as Position, "{what}: {lease:?}");
        assert_eq!(self.p.history(lease.slot), prompt[..at as usize], "{what}: the slot holds the restored prefix and nothing else");
        let prefixes = Model::prefixes(&prompt[..at as usize]);
        let drafted = self.p.drafted(lease.slot);
        assert!(drafted == at || !drafts && drafted < at, "{what}: the drafter's rows of {drafted} tokens");
        let may_be_wrong = self.may_be_wrong(lease.slot);
        let mut resumed_wrong = false;
        for l in 0..self.model.0.kv_layers as usize {
            for part in 0..2 {
                let want = self.model.rows(self.model.there(&prefixes, drafted, l), 0, l, part);
                let right = self.read_rows(lease.slot, l, part, want.len()) == want;
                assert!(right || may_be_wrong, "{what}: layer {l}, part {part}");
                resumed_wrong |= !right;
            }
        }
        if self.p.grid() {
            let want = self.model.state(&prompt[..at as usize]);
            let right = self.read(self.p.ring_entry(lease.slot, lease.ring_base).dev, want.len()) == want;
            assert!(right || may_be_wrong, "{what}: the GDP state");
            resumed_wrong |= !right;
        }

        // Who it came from, and what the slot lost for it.
        let now = self.p.stats();
        let from_tier = now.tier.restores - was.tier.restores;
        assert_eq!(from_tier, (tier > slots) as u64, "{what}: the RAM tier serves what no slot has");
        assert_eq!(now.tier.restored_tokens - was.tier.restored_tokens, tier.saturating_sub(slots), "{what}");
        assert_eq!(now.restored_tokens - was.restored_tokens, at);
        let mine = &before[lease.slot as usize];
        if self.p.pages.is_some() {
            self.note_gone(&before, &prompt[..at as usize], was.checkpoints < was.checkpoint_capacity);
            assert!(now.pages.copies - was.pages.copies <= 1, "{what}: more than one page copied");
            self.covered.from_published += (from_tier == 0 && at > 0 && !self.offered(&before[..now.slots as usize], &prompt, drafts, at)) as u64;
        }
        let own_slot = now.slots_evicted == was.slots_evicted && !mine.history.is_empty() || now.in_place > was.in_place;
        let keep = if own_slot { mine.history.iter().zip(&prompt).take_while(|(a, b)| a == b).count() as Position } else { 0 };
        let keep = if drafts { keep.min(mine.drafted) } else { keep };
        if self.p.pages.is_none() {
            self.note_lost(lease.slot, mine, keep.min(at));
        }
        self.covered.requests += 1;
        self.covered.from_slots += (at > 0 && from_tier == 0) as u64;
        self.covered.from_tier += from_tier;
        self.covered.into_own_slot += (from_tier > 0 && own_slot) as u64;
        self.covered.at_prompt_end += (from_tier > 0 && at % 64 != 0) as u64;
        self.covered.resumed_wrong += resumed_wrong as u64;

        let text = prompt[..at as usize].to_vec();
        let base = lease.ring_base;
        let stores = policy == CachePolicy::UseAndStore;
        self.prompts.push(prompt.clone());
        self.running.push(Request { lease, prompt, stores, drafts, text, base, next: 0, steps: self.rng.below(self.most_steps), wrong: false });
        self.check_everything();
        if self.rng.one_in(8) {
            self.restored_further();
        }
        let r = self.running.len() - 1;
        if self.running[r].text.len() + 1 == self.running[r].prompt.len() {
            self.prefilled(r);
        }
    }

    /// Whether one of `slots` could have been resumed from at `at`.
    fn offered(&self, slots: &[Holds], prompt: &[TokenId], drafts: bool, at: Position) -> bool {
        self.brute_force(prompt, drafts, slots, &[]).0 >= at
    }

    /// Writes the KV rows of the positions after `r.text` as if `tokens` were fed there.
    fn write_rows(&mut self, i: usize, tokens: &[TokenId]) {
        let (from, drafts) = (self.running[i].text.len(), self.running[i].drafts);
        let prefixes = Model::prefixes(&[&self.running[i].text[..], tokens].concat());
        self.p.ensure_kv(&self.running[i].lease, (from + tokens.len()) as Position, &mut self.b).unwrap();
        for l in 0..self.model.0.kv_layers as usize {
            for part in 0..2 {
                let mut rows = self.computed(i, self.model.rows(&prefixes, from, l, part));
                if self.model.is_drafters(l) && !drafts {
                    rows.fill(RUBBISH);
                }
                self.write_at(i, l, part, from as Position, &rows);
            }
        }
    }

    fn write_ring(&mut self, r: usize, entry: u32, bytes: &[u8]) {
        if self.p.grid() {
            let dev = self.p.ring_entry(self.running[r].lease.slot, entry).dev;
            self.b.write(dev, bytes).unwrap();
        }
    }

    /// A tier behind the pool takes the last lease further, as the SSD prefix cache does.
    fn restored_further(&mut self) {
        let r = self.running.len() - 1;
        let (from, end) = (self.running[r].text.len(), self.running[r].prompt.len() - 1);
        let to = if self.rng.one_in(2) { end } else { end / 64 * 64 };
        if to <= from {
            return;
        }
        let tokens = self.running[r].prompt[from..to].to_vec();
        self.write_rows(r, &tokens);
        let entry = (self.running[r].base + 1) % 4;
        let state = self.model.state(&self.running[r].prompt[..to]);
        self.write_ring(r, entry, &state);
        let r = &mut self.running[r];
        self.p.commit(&mut r.lease, &tokens, to as Position);
        r.text.extend(&tokens);
        (r.lease.restored_to, r.lease.ring_base, r.base) = (to as Position, entry, entry);
        self.p.store_checkpoint(&mut r.lease, to as Position, CheckpointKind::Tail, entry as u8, &mut self.b).unwrap();
        self.check_everything();
    }

    /// One prefill pass, one decode step, or the end.
    fn advance(&mut self, i: usize) {
        let r = &self.running[i];
        let (len, prompt) = (r.text.len(), r.prompt.len());
        // What others copy is a prompt, more often than an answer.
        let wrong = self.faulty && self.rng.one_in(if len + 1 < prompt { 5 } else { 20 });
        self.running[i].wrong |= wrong;
        let r = &self.running[i];
        if self.rng.one_in(60) {
            let outcome = if self.rng.one_in(2) { Outcome::Cancelled } else { Outcome::Faulted };
            self.close(i, outcome);
        } else if len + 1 < prompt {
            self.prefill_pass(i);
        } else if r.steps == 0 || len as u64 + 4 > CAPACITY {
            self.close(i, Outcome::Ok);
        } else {
            self.decode_step(i);
        }
    }

    fn prefill_pass(&mut self, i: usize) {
        let r = &self.running[i];
        let (start, end) = (r.text.len() as Position, r.prompt.len() as Position - 1);
        let len = self.p.prefill_pass_rows(&r.lease, start, self.max_rows.min((end - start) as u32));
        assert!(len > 0 && start + len as Position <= end);
        let upto = (start + len as Position) as usize;
        let tokens = r.prompt[start as usize..upto].to_vec();
        self.write_rows(i, &tokens);
        let positions = self.p.wanted_checkpoints(&self.running[i].lease, start, len).positions(start);
        for (k, &at) in positions.iter().enumerate() {
            let state = self.computed(i, self.model.state(&self.running[i].prompt[..at as usize]));
            self.b.write(self.p.checkpoint_staging() + (k * state.len()) as u64, &state).unwrap();
        }
        let entry = (self.running[i].base + 1) % 4;
        let state = self.computed(i, self.model.state(&self.running[i].prompt[..upto]));
        self.write_ring(i, entry, &state);
        if self.rng.one_in(40) {
            // It ran, and nobody will know: the client is gone, before the commit or before the
            // checkpoints too.
            if self.rng.one_in(2) {
                self.p.absorb_checkpoints(&mut self.running[i].lease, &positions, &mut self.b).unwrap();
            }
            return self.close(i, Outcome::Cancelled);
        }
        let r = &mut self.running[i];
        self.p.absorb_checkpoints(&mut r.lease, &positions, &mut self.b).unwrap();
        self.p.commit(&mut r.lease, &tokens, upto as Position);
        r.text.extend(&tokens);
        r.base = entry;
        if upto as Position == end {
            self.prefilled(i);
        }
    }

    fn prefilled(&mut self, i: usize) {
        let r = &mut self.running[i];
        let end = r.prompt.len() as Position - 1;
        if r.lease.restored_to < end {
            self.p.store_checkpoint(&mut r.lease, end, CheckpointKind::Turn, r.base as u8, &mut self.b).unwrap();
        }
        r.next = r.prompt[end as usize];
    }

    /// A window of the last token and up to two drafts, of which some are right. Every row leaves its
    /// KV row, and a ring entry: the state after it, or no more than factors.
    fn decode_step(&mut self, i: usize) {
        let k = self.rng.below(3) as usize;
        let drafts = self.words(k as u64);
        let r = &self.running[i];
        let window: Vec<TokenId> = std::iter::once(r.next).chain(drafts).collect();
        let (from, base) = (r.text.len(), r.base);
        if let Err(e) = self.p.ensure_kv(&self.running[i].lease, (from + window.len()) as Position, &mut self.b) {
            // No page for the window, whatever the idle ones gave: the answer ends here.
            assert!(matches!(e, StateError::NoPages { .. }), "{e}");
            let s = self.p.stats().pages;
            assert_eq!((s.free - s.reserved, s.idle), (0, 0), "seed {}: there was a page left", self.seed);
            self.covered.starved += 1;
            return self.close(i, Outcome::Ok);
        }
        let kept = 1 + self.rng.below(k as u64 + 1) as usize;
        self.write_rows(i, &window);
        for row in 0..window.len() {
            let after = [&self.running[i].text[..], &window[..=row]].concat();
            let whole = !self.factors || row == 0 || after.len() % 64 == 0;
            let state = if whole { self.computed(i, self.model.state(&after)) } else { vec![FACTORS; self.model.0.recurrent_bytes as usize] };
            self.write_ring(i, (base + 1 + row as u32) % 4, &state);
        }
        let upto = (from + kept) as Position;
        let r = &mut self.running[i];
        self.p.commit(&mut r.lease, &window[..kept], upto);
        r.text.extend(&window[..kept]);
        r.base = (base + kept as u32) % 4;
        r.steps -= 1;
        let grid = (from as Position / 64 + 1) * 64;
        if grid <= upto {
            let entry = (base + (grid - from as Position) as u32) % 4;
            self.p.store_checkpoint(&mut r.lease, grid, CheckpointKind::Tail, entry as u8, &mut self.b).unwrap();
        }
        // Whatever the model says next; one that drafts nothing right is as good as any.
        r.next = 5_000 + self.rng.below(2) as TokenId;
        if self.rng.one_in(6) {
            self.store_what_is_no_state(i, from as Position);
        }
    }

    /// An engine that gets it wrong: a position nobody has committed, one a draft row ended at, or one
    /// whose ring entry has been written over since. The pool must not take any of them.
    fn store_what_is_no_state(&mut self, i: usize, from: Position) {
        let r = &mut self.running[i];
        let len = r.text.len() as Position;
        let at = match self.rng.below(3) {
            0 => floor64(len) + 64,
            1 if len % 64 != 0 => len,
            _ if floor64(from) > 0 => floor64(from),
            _ => return,
        };
        let entry = self.rng.below(4) as u8;
        let kind = self.rng.pick(&[CheckpointKind::Tail, CheckpointKind::Turn, CheckpointKind::Anchor]);
        self.p.store_checkpoint(&mut r.lease, at, kind, entry, &mut self.b).unwrap();
        self.refused_states += (self.p.grid() && r.stores) as u64;
    }

    fn close(&mut self, i: usize, outcome: Outcome) {
        // Now at the latest the engine finds out.
        let outcome = if self.running[i].wrong { Outcome::Faulted } else { outcome };
        // A step that was still running when the request ended, or whatever a fault leaves.
        let from = if outcome == Outcome::Faulted { 0 } else { self.running[i].text.len() as u64 };
        for (at, positions) in self.may_write(self.running[i].lease.slot, from) {
            for (l, part) in (0..self.model.0.kv_layers as usize).flat_map(|l| [(l, 0), (l, 1)]) {
                self.write_at(i, l, part, at, &vec![RUBBISH; (positions * self.model.width(part)) as usize]);
            }
        }
        let r = self.running.swap_remove(i);
        let ring = vec![RUBBISH; self.model.0.recurrent_bytes as usize];
        if self.p.grid() {
            (0..4).for_each(|e| self.b.write(self.p.ring_entry(r.lease.slot, e).dev, &ring).unwrap());
        }
        self.texts.push(r.text);
        let (slot, in_tier) = (r.lease.slot, self.p.stats().tier.points);
        let doubted = |p: &HostStatePool| p.slots.iter().filter(|s| s.doubtful).count() as u64;
        let before = doubted(&self.p);
        self.p.release(r.lease, outcome);
        if outcome == Outcome::Faulted {
            assert!(self.p.history(slot).is_empty() && self.p.checkpoints(slot).is_empty(), "slot {slot} still holds what a faulted request has left");
            self.covered.doubted += doubted(&self.p).saturating_sub(before);
            self.covered.emptied += in_tier - self.p.stats().tier.points;
        }
        self.check_everything();
    }
}

/// Says which history failed.
struct Named(u64);

impl Drop for Named {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("this was history {0}: SPARKPLUG_TREE_SEED={0} SPARKPLUG_TREE_HISTORIES=1 runs it alone", self.0);
        }
    }
}

/// Deliverable of ADR-006, "How it is tested": no history loses a prefix that is there, and none
/// resumes from a byte that a cold run would not have computed.
#[test]
fn every_restore_is_the_longest_prefix_there_is_and_byte_for_byte_a_cold_run() {
    histories(false);
}

/// The same of a shared pool (ADR-017), with conversations that lost their slot and not their pages.
#[test]
fn every_restore_from_a_shared_pool_is_the_longest_prefix_too_and_no_page_is_lost() {
    histories(true);
}

fn histories(shared: bool) {
    let env = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (first, histories) = (env("SPARKPLUG_TREE_SEED", 0), env("SPARKPLUG_TREE_HISTORIES", 300));
    let mut all = Covered::default();
    for seed in first..first + histories {
        let _name = Named(seed);
        let mut w = World::new(seed, shared);
        let steps = 60 + w.rng.below(400);
        w.run(steps);
        let c = w.covered;
        all.requests += c.requests;
        all.from_slots += c.from_slots;
        all.from_tier += c.from_tier;
        all.into_own_slot += c.into_own_slot;
        all.at_prompt_end += c.at_prompt_end;
        all.held_back += c.held_back;
        all.evicted += c.evicted;
        all.refused += c.refused;
        all.never_full += c.never_full;
        all.refused_states += c.refused_states;
        all.resumed_wrong += c.resumed_wrong;
        all.doubted += c.doubted;
        all.emptied += c.emptied;
        all.bytes += c.bytes;
        all.waited += c.waited;
        all.starved += c.starved;
        all.from_published += c.from_published;
        all.copies += c.copies;
        all.given_up += c.given_up;
    }
    println!("prefix cache oracle: {histories} histories, {all:?}");
    if histories >= 100 {
        let c = &all;
        let every = [c.from_slots, c.from_tier, c.into_own_slot, c.at_prompt_end, c.held_back, c.evicted, c.refused, c.never_full, c.refused_states];
        let pages = [c.waited, c.starved, c.from_published, c.copies, c.given_up];
        assert!(!shared || pages.iter().all(|&n| n > 0), "some case never came up: {all:?}");
        let faults = [c.resumed_wrong, c.doubted, c.emptied];
        assert!(every.iter().chain(&faults).all(|&n| n > 0), "some case never came up: {all:?}");
    }
}

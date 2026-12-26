//! `StatePool`: slots, the GDP state ring, GDP checkpoints and the prefix cache
//! (ARCHITECTURE.md §3.4, §8).
//!
//! The retention and matching policy is shared code; adapters only provide memory.
//!
//! **Matching.** KV rows are positional and GDP state is cumulative, so a prefix can be resumed
//! only where a GDP checkpoint exists: on the 64-token grid, and before the last token of a prompt.
//! One walk through the prefix tree (`tree`) finds the longest common prefix `H` of the prompt and
//! every slot's token history; a slot's restore point `R` is its largest checkpoint at or below
//! `min(H, prompt.len − 1)`, and the slot with the largest `R` wins. A slot another request holds is
//! always *forked*: KV rows `[0, R)` and the checkpoint at `R` are copied into an idle slot, so
//! every slot shares one prefix cache without aliasing mutable state. An idle slot is reused *in
//! place* (`context_len ← R`, later checkpoints dropped) when the prompt continues its conversation
//! — it contains the conversation's first prompt and shares at least `fork_threshold` of the slot's
//! history — or when the slot is the one a cold start would evict anyway; otherwise the prefix is
//! forked into the least recently used idle slot, so two conversations that share only a system
//! prompt keep their own state.
//!
//! **The RAM tier** (`tier`, off unless [`HostStatePool::with_ram_tier`] gives it a budget) keeps
//! what a slot loses when it is recycled or rewound. The same walk finds it, and where it reaches
//! deeper than every slot, the prefix is copied from it: into the slot whose conversation the prompt
//! continues, else into the least recently used idle one. Copying takes place in `acquire` only. So
//! what the checkpoint budget evicts while a request runs is not kept: a step does not wait for it.
//!
//! **Only whole states are copied out** of a slot: KV rows of committed positions, and a GDP state
//! that is stored in full. In a ring, that is the state on the grid, and the one a prefill or a
//! restore ends with; after a draft row a kernel may leave no more than the factors of its update
//! (`SPK_GDP_FACTOR_COMMIT`). The pool holds [`StatePool::store_checkpoint`] and
//! [`StatePool::absorb_checkpoints`] to that and stores nothing else, so every checkpoint, and with
//! it whatever a fork, the RAM tier or the SSD prefix cache copies, is a state some request can
//! resume from.
//!
//! **Faults.** What a request computed that ends [`Outcome::Faulted`] may be wrong from any row on, and
//! others may have copied from its slot while it ran. So each holder of state, a slot or the RAM tier,
//! knows whose rows were copied into it, straight from their slot or by way of another holder, for as
//! long as those requests run. A fault then takes the copies with it. A slot that another request holds
//! by then stays that one's, but nobody else resumes from it, and it is empty afterwards.
//!
//! **The drafter's KV rows** are written by requests that draft, and by no others. How far they go is
//! kept with every prefix, in a slot ([`StatePool::drafted`]) and in the RAM tier: a request that drafts
//! resumes within them and computes the rest again; one that does not resumes anywhere.
//!
//! **Retention.** A checkpoint is kept for one or more reasons:
//!
//! - *tail* — the two most recent grid positions of the slot: the next turn extends them;
//! - *turn* — `floor64(prompt end)` and `floor64(response end)` of each of the slot's last
//!   `turn_keep` requests (and the grid position a repeat of the prompt restores from): regenerate,
//!   edit;
//! - *branch* — a turn checkpoint where a prompt parted from a cached history. Two requests have
//!   shared the prefix up to there, and the next one that begins alike resumes from it;
//! - *anchor* — every `anchor_interval` tokens: deep rewind without recomputing from 0.
//!
//! **Eviction.** All checkpoints share `checkpoint_budget` bytes. A new checkpoint takes a free
//! record, or else evicts, slot by slot from the least recently used: its plain turn checkpoints,
//! oldest first, then its anchors, coarsest spacing last, then its branch checkpoints, oldest first.
//! The deepest checkpoint before the end of the slot's last prompt goes after all of these, whatever it
//! is kept for: a prompt that begins like that one and ends in another way has nothing nearer to resume
//! from. That one and those after it are what the next turn of the conversation goes on from, and no
//! conversation gives them up while another one has something before its own to spare. So the anchors of a
//! long prompt do not cost others their place, however many conversations there are. Tails go only with
//! their slot: when nothing else is left, the tail of an active request evicts the least recently used
//! idle slot whole.
//!
//! **Hints.** A request can say how long its state is worth keeping and how much it matters beside that of
//! others ([`CacheRetention`]). Wherever these rules say "least recently used", in the choice of an idle slot, of
//! the memory to take back and of the slot whose checkpoints go first, a slot whose hint stands higher goes
//! later, and among slots that stand alike the least recently used goes first, as ever. The hint of a slot is
//! that of the request that last used it. It is a preference: no request waits or fails for another one's.
//! And it takes no more from others than its conversation needs. Of the checkpoints it keeps those the next turn
//! goes on from. The others, most of them anchors, go as if there were no hint. What has [`CachePriority::Low`]
//! gives up all but its tails before anybody else gives up an anchor. And a conversation at work loses its slot to one that waits once
//! at most: if it came back to find its state gone, it stands above the others until it has been silent for a
//! minute. Only [`CachePriority::High`] stands above that.
//!
//! **Memory on demand.** Where the backend has it ([`Backend::alloc_demand`]), the KV rows and indexer keys
//! of a slot are addresses without memory until a request gets there ([`StatePool::ensure_kv`]), and no more
//! than those: rings, checkpoints and the RAM tier are taken whole, as ever. A slot always has memory for its
//! history. When its lease ends ([`StatePool::release_with_backend`]) it keeps that, if the request stored for
//! others, and gives back the rest; a request that stored nothing leaves only what the slot could be resumed
//! from before it, and a fault or [`CachePolicy::Bypass`] leaves nothing. A lease begins with zeros behind
//! what it resumes from, whoever had the slot before. If the machine has no memory for a slot to grow, idle
//! slots give theirs, the least recently used first, and with it what they cached; if that is not enough, the
//! request that asked hears [`BackendError::OutOfMemory`], and nobody else notices.
//!
//! **A shared pool** ([`HostStatePool::shared`], ADR-017). Slots have no arenas then: they take pages of 256
//! positions from one pool, and a page table says which. What is said above holds, with these differences:
//!
//! - a fork names the pages of the prefix once more and copies at most the one it ends in, so that a slot's
//!   end always lies in a page that the slot alone names;
//! - a conversation whose slot goes to another one is not lost. It is *published*: its pages and checkpoints
//!   stay where they are, behind the slots, and a prompt that continues it takes it up again as it would an
//!   idle slot. Hints, checkpoints and faults treat it as one;
//! - a request has the pages of its prompt and the first of its answer before it starts, or it does not
//!   start ([`StateError::NoPages`]). For its pages, idle and published conversations are given up in the order
//!   above, but for those that would free none, and the RAM tier takes over what it can.
use std::collections::HashSet;
use std::time::Duration;

use crate::arch::{GridBitmap, StateGeometry};
use crate::backend::{Backend, Buf, BufSlice, Dev, MemClass, SpkSlotView};
use crate::error::{BackendError, StateError};
use crate::ids::{floor64, Position, SlotId, TokenId};
use crate::telemetry::RestoreSource;

use arena::{Arena, Rows};
pub use loss::{Known, LostPrefixes, Place, Trace};
use paged::PagedPoolConfig;
use retain::{standing, Kept, Standing, AT_WORK, AT_WORK_FOR, NOTHING_TO_LOSE, PLAIN};
pub use retain::{CacheKey, CachePriority, CacheRetention, RetentionClock, RetentionLimits};
use shared::{refused, SharedKv, Source, PAGE};
use tier::{Hit, Losing, Tier};
pub use tier::{TierMonitor, TierStats};
use tree::{common, NodeId, Tree, STRIP};

mod arena;
#[cfg(test)]
mod demand_tests;
mod loss;
#[cfg(test)]
mod oracle;
pub mod paged;
mod retain;
#[cfg(test)]
mod retain_tests;
mod shared;
#[cfg(test)]
mod shared_tests;
mod tier;
mod tree;

/// How a request uses the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CachePolicy {
    /// Restores the longest cached prefix and keeps checkpoints for later requests.
    #[default]
    UseAndStore,
    /// Restores the longest cached prefix; stores no checkpoint.
    UseOnly,
    /// Starts cold and stores nothing; the slot is the first one reused afterwards.
    Bypass,
}

/// Why a checkpoint is retained. A checkpoint kept for several reasons reports the first that holds:
/// tail, then anchor, then turn. A branch checkpoint is a turn checkpoint.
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
    /// Evicts the slot, and whatever was copied out of it while the lease ran.
    Faulted,
}

/// A slot handed to one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotLease {
    pub slot: SlotId,
    /// Positions `< restored_to` are reused; prefill starts here.
    pub restored_to: Position,
    /// The longest prefix the prompt shares with the history the lease was restored from.
    pub shared_prefix: Position,
    /// Where they came from: whoever restores more sets it.
    pub from: RestoreSource,
    /// What the prefix cache had of the prompt when the lease was made, and what it no longer had. `None`:
    /// it was not asked.
    pub known: Option<Known>,
    /// The ring entry holding the restored (or zero) GDP state.
    pub ring_base: u32,
    prompt_len: Position,
    policy: CachePolicy,
    /// The grid position where the prompt leaves the closest cached history. Its checkpoint is a turn
    /// checkpoint, whether prefill makes it or the prompt resumes from it, so the next request that
    /// shares the prefix finds one. 0 when there is none.
    branch: Position,
    /// Whether that history goes on without the prompt: then the checkpoint at `branch` is a branch
    /// checkpoint. Otherwise the prompt continues it, as the next turn of a conversation does.
    parts: bool,
    /// Whether the request writes the drafter's KV rows.
    drafts: bool,
}

impl SlotLease {
    fn stores(&self) -> bool {
        self.policy == CachePolicy::UseAndStore
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub slots: u32,
    pub slots_used: u32,
    pub checkpoints: u32,
    pub checkpoint_capacity: u32,
    /// Checkpoints not stored because no record could be freed for them.
    pub checkpoints_dropped: u64,
    /// Checkpoints not stored because the state was not one to resume from: not committed, or not
    /// stored in full. The caller broke the contract of [`StatePool::store_checkpoint`].
    pub checkpoints_refused: u64,
    pub restored_tokens: u64,
    /// Slots currently leased to active requests.
    pub slots_leased: u32,
    /// Prefixes copied out of another slot (leased, or sharing less than `fork_threshold`).
    pub forks: u64,
    /// KV arena bytes holding committed positions (KV rows + indexer keys, all layers, all slots).
    pub kv_bytes_used: u64,
    pub kv_bytes_reserved: u64,
    /// Of the reserved bytes, those that have memory now: all of them, unless the arenas are memory on demand.
    pub kv_bytes_committed: u64,
    /// Idle slots that gave their memory, and what they cached, for another to grow.
    pub kv_slots_reclaimed: u64,
    /// Times a slot found no memory to grow, when no idle slot had any left to give.
    pub kv_growth_refused: u64,
    /// GDP state rings (one per slot).
    pub ring_bytes: u64,
    pub checkpoint_bytes: u64,
    /// Retained checkpoints by [`CheckpointKind`].
    pub tail_checkpoints: u32,
    pub turn_checkpoints: u32,
    pub anchor_checkpoints: u32,
    /// Checkpoints evicted under the budget to make room for a newer one.
    pub checkpoints_evicted: u64,
    /// Idle slots whose cached state was dropped whole: reused by a cold start or a fork, or
    /// evicted so that an active request keeps its tail.
    pub slots_evicted: u64,
    /// Leases that reused a slot in place.
    pub in_place: u64,
    /// Leases that started from an empty state.
    pub cold: u64,
    /// The RAM tier. Leases that resumed from it count in `tier.restores`, and not as forks, in
    /// place or cold.
    pub tier: TierStats,
    /// The shared pool of KV pages; all zeros where every slot has an arena.
    pub pages: PageStats,
}

/// A shared pool of KV pages (ADR-017), and what came of it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PageStats {
    /// Pages of the pool, of [`KvPoolConfig::PAGE`] positions each.
    pub total: u32,
    /// Pages that one slot can have.
    pub per_slot: u32,
    pub free: u32,
    /// Free pages that are promised to running requests.
    pub reserved: u32,
    /// Pages that more than one conversation names.
    pub shared: u32,
    /// Pages that only conversations without a running request name: what others can still have.
    pub idle: u32,
    /// The most pages that were in use at a time.
    pub peak: u32,
    /// Pages copied because a request went on in the middle of one that others name too.
    pub copies: u64,
    /// Conversations that are kept without a slot.
    pub published: u32,
    /// Idle conversations given up for the pages they held, or because there were too many.
    pub evicted: u64,
}

/// At most this many prefill checkpoints per pass (staging records).
pub const MAX_PASS_CHECKPOINTS: usize = 4;

pub trait StatePool: Send {
    fn geometry(&self) -> &StateGeometry;
    /// Says which picture the [mark](crate::picture::mark_of) `id` stands for, before a prompt that has it is shown to
    /// the pool. A pool that lives as long as its process has no use for it: there the mark is name enough.
    fn picture(&mut self, _id: TokenId, _digest: &crate::picture::PictureDigest) {}
    /// Leases a slot and restores the longest cached prefix of `prompt` into it. A request that `drafts`
    /// attends to the drafter's KV rows of the whole prefix, so it gets one that has them all
    /// ([`StatePool::drafted`]). Any other request gets the longest there is, and writes no such rows.
    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError>;
    /// Like [`StatePool::acquire_for`], with a preference to leave a protected parent in its slot.
    fn acquire_with(
        &mut self,
        prompt: &[TokenId],
        policy: CachePolicy,
        drafts: bool,
        _fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<SlotLease, StateError> {
        self.acquire_for(prompt, policy, drafts, sink)
    }
    /// [`StatePool::acquire_for`] a request that writes every row there is.
    fn acquire(&mut self, prompt: &[TokenId], policy: CachePolicy, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.acquire_for(prompt, policy, true, sink)
    }
    /// Positions guaranteed by the initial lease for a prompt of this length, including the prompt.
    /// Zero if the pool makes no such guarantee.
    fn initial_positions(&self, _prompt: Position) -> Position {
        0
    }
    /// Where [`StatePool::acquire_for`] would resume `prompt` from what the pool keeps besides its slots — a RAM
    /// tier, an SSD — if that is further than `at`, where a slot has it. What the slots have,
    /// [`StatePool::history`], [`StatePool::drafted`] and [`StatePool::checkpoints`] tell.
    fn beyond_slots(&self, _prompt: &[TokenId], _at: Position, _drafts: bool) -> Option<Position> {
        None
    }
    /// Records that positions `< upto` of the leased slot are final: `tokens` are the ids of the
    /// positions committed since the last call.
    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position);
    /// Rows of the prefill pass that starts at `start`: at most `max_rows`, and never past the
    /// prompt. A pool ends a pass early when the pass would cross more checkpoints it has to keep
    /// than there are staging records, so no anchor is lost to a long pass.
    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
        lease.prompt_len.saturating_sub(start).min(max_rows as Position) as u32
    }
    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap;
    /// Copies the state after exactly tokens `[0, at)` out of a ring entry. It has to be a whole one:
    /// `at` lies in what the last [`StatePool::commit`] of the lease committed, and either on the
    /// grid, or it is the slot's current length and prefill ends there (before the prompt's last
    /// token) or a restore did. Anything else is not stored.
    fn store_checkpoint(&mut self, lease: &mut SlotLease, at: Position, kind: CheckpointKind, ring_entry: u8, sink: &mut dyn Backend)
        -> Result<(), StateError>;
    /// Address of the staging records prefill writes its checkpoints to (`MAX_PASS_CHECKPOINTS`).
    fn checkpoint_staging(&self) -> Dev;
    /// Moves checkpoints a prefill pass wrote to staging into the store, after the pass has
    /// completed and before it is committed.
    fn absorb_checkpoints(&mut self, lease: &mut SlotLease, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        self.absorb_checkpoints_at(lease, 0, positions, sink)
    }
    /// Absorb only this segment's records, starting at `record` in the shared staging buffer.
    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError>;
    fn release(&mut self, lease: SlotLease, outcome: Outcome);
    /// What the request of `lease` says about keeping its state once it has ended ([`CacheRetention`]): called
    /// once, after the slot was acquired, for a request whose hint asks for something. A slot has the hint of
    /// the request that last used it, so one that is not told has none. A pool that keeps no order by hints has
    /// nothing to do.
    fn retain(&mut self, _lease: &SlotLease, _hint: &CacheRetention) {}
    /// Gives positions `[0, upto)` of the leased slot their memory, before a pass or a step writes them. A pool
    /// whose slots have all of theirs from the start has nothing to do. [`BackendError::OutOfMemory`], inside
    /// [`StateError::Backend`], if the machine has none left, even with what idle slots could give: the slot is
    /// as it was, and the request is its caller's to end.
    fn ensure_kv(&mut self, _lease: &SlotLease, _upto: Position, _backend: &mut dyn Backend) -> Result<(), StateError> {
        Ok(())
    }
    /// [`StatePool::release`], for a caller that has the backend at hand: memory the slot does not keep goes
    /// back to the machine now.
    fn release_with_backend(&mut self, lease: SlotLease, outcome: Outcome, _backend: &mut dyn Backend) {
        self.release(lease, outcome)
    }
    /// One bounded unit of the work the pool keeps for idle time. The engine calls it while no
    /// request is active and the queue is empty; a request that arrives meanwhile waits for one
    /// unit at most. Returns how long the engine may wait for a request before it calls again,
    /// `None` if nothing is left until the next request.
    fn maintain(&mut self, _backend: &mut dyn Backend) -> Option<Duration> {
        None
    }
    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView;
    fn stats(&self) -> PoolStats;
    /// The committed token history of a slot (observability and tests).
    fn history(&self, slot: SlotId) -> Vec<TokenId>;
    /// How much of a slot's history, from its first token on, has the drafter's KV rows.
    fn drafted(&self, slot: SlotId) -> Position;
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

/// A pool of KV pages that all slots share ([`HostStatePool::shared`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPoolConfig {
    /// Positions it has memory for, for all conversations together; rounded up to whole pages of 256.
    pub positions: u64,
    /// Conversations that stay when their slot goes to another one, at most. There are never more than can have
    /// a checkpoint each, nor more than the pool has pages.
    pub published: u32,
    /// Pages a request is promised beyond its prompt when it starts, and again each time it has used them up.
    pub quantum: u32,
}

impl KvPoolConfig {
    /// Positions of a page.
    pub const PAGE: Position = PAGE;

    /// As many published conversations as there can be, and 4,096 positions of an answer at a time.
    pub fn of(positions: u64) -> KvPoolConfig {
        KvPoolConfig { positions, published: u32::MAX, quantum: 16 }
    }

    /// Whole pages of `positions`.
    pub fn pages(&self) -> u64 {
        self.positions.div_ceil(PAGE)
    }

    /// What the page tables of `slots` slots take that can have `capacity` positions each.
    pub fn table_bytes(slots: u32, capacity: u64) -> u64 {
        PagedPoolConfig::for_context(PAGE as u32, 0, slots, capacity, 0).table_bytes()
    }

    /// What the KV rows and indexer keys of the pool take.
    pub fn bytes(&self, geom: &StateGeometry) -> u64 {
        self.pages() * PAGE * geom.kv_layers as u64 * (geom.kv_row_bytes as u64 + geom.index_key_bytes as u64)
    }
}

impl Default for PoolConfig {
    fn default() -> Self {
        PoolConfig { slots: 8, capacity_tokens: 131_072, checkpoint_budget: 4 << 30, turn_keep: 8 }
    }
}

/// Default spacing of anchor checkpoints, in tokens.
pub const DEFAULT_ANCHOR_INTERVAL: u32 = 4_096;
/// Default share of an idle slot's history a prompt must match to reuse the slot in place.
pub const DEFAULT_FORK_THRESHOLD: f32 = 0.5;

const TAIL: u8 = 1;
const TURN: u8 = 2;
const ANCHOR: u8 = 4;
/// A turn checkpoint where a prompt parted from a cached history. It never comes without `TURN`, and
/// `turn_keep` retires both at once; what it adds is its place in the order of eviction.
const BRANCH: u8 = 8;
/// Tail checkpoints a slot keeps.
const TAILS: usize = 2;

struct Slot {
    arena: Arena,
    /// `ring_entries × recurrent_bytes`: this slot's own GDP state ring.
    ring: Buf,
    history: Vec<TokenId>,
    /// Length of the history before its last commit. The ring entries of older rows may have been
    /// written over.
    committed_from: Position,
    /// How much of the history requests that store have computed.
    stored: Position,
    /// How much of the history has the drafter's KV rows ([`StatePool::drafted`]).
    drafted: Position,
    last_used: u64,
    leased: bool,
    /// Which lease it is, or was last.
    lease: u64,
    /// The leases that still ran when something they may have computed was copied into this slot.
    copied: Vec<u64>,
    /// One of those has faulted since, while a request holds this slot: nobody else resumes from it.
    doubtful: bool,
    /// Storing requests this slot's conversation has served: the clock of turn retention.
    turn: u64,
    /// Length of the prompt that started this slot's conversation. A prompt that does not contain
    /// it is another conversation, however long the prefix they share (a system prompt).
    first_prompt: Position,
    /// Length of the prompt of its last request that stores: the next prompt that begins like it parts from
    /// it before here, and not in the answer.
    last_prompt: Position,
    /// Its conversation came here because the slot it had before was given up: it came back, and its state was gone.
    displaced: bool,
    /// When its last request ended, by the clock of the hints: zero before a request has given one.
    ended_at: Duration,
    /// The hint of the request that last used the slot, as far as it was granted ([`StatePool::retain`]).
    kept: Option<Kept>,
}

/// What a checkpoint record holds.
#[derive(Clone, Copy)]
struct Owner {
    slot: SlotId,
    at: Position,
    /// `TAIL | TURN | ANCHOR | BRANCH`; a record nothing asks for is freed.
    roles: u8,
    /// The slot's turn that last named this a turn checkpoint.
    turn: u64,
}

impl Owner {
    fn kind(&self) -> CheckpointKind {
        if self.roles & TAIL != 0 {
            CheckpointKind::Tail
        } else if self.roles & ANCHOR != 0 {
            CheckpointKind::Anchor
        } else {
            CheckpointKind::Turn
        }
    }
}

#[derive(Clone, Copy)]
struct Record {
    buf: Buf,
    owner: Option<Owner>,
}

/// The state pool of every backend, over memory from its allocator that the host can address.
pub struct HostStatePool {
    geom: StateGeometry,
    cfg: PoolConfig,
    /// Anchor spacing in tokens, a multiple of 64; 0 keeps no anchors.
    anchor_interval: Position,
    fork_threshold: f32,
    /// Those that requests can have, and behind them, in a shared pool, published conversations.
    slots: Vec<Slot>,
    /// The pages of all slots, where they have no arenas (ADR-017).
    pages: Option<SharedKv>,
    /// Published conversations there may be at most, and the pages a request is promised beyond its prompt.
    published: usize,
    quantum: u32,
    /// A conversation has been published since the last check of the two limits.
    publication_pending: bool,
    /// Finds every cached prefix, in the slots and in the RAM tier.
    tree: Tree,
    tier: Option<Tier>,
    /// The leases that still ran when something they may have computed was copied into the RAM tier.
    in_tier: Vec<u64>,
    records: Vec<Record>,
    staging: Option<Buf>,
    /// One recurrent state of zeros a cold acquire copies from, device to device: scratch-class
    /// memory starts zeroed and nothing writes this block. (Zeros copied from a fresh host buffer
    /// cost 11 ms or 200 ms at NemoChonk-Nano's 28 MB, depending on how the pages fault.)
    zero: Option<Buf>,
    clock: u64,
    stats: PoolStats,
    /// The device refused to take memory back when a lease ended. The next call with a backend says so.
    memory_fault: Option<BackendError>,
    /// What is granted of the hints of requests ([`CacheRetention`]).
    limits: RetentionLimits,
    time: RetentionClock,
    /// Whether any request has been granted a hint yet. Until then nobody reads the clock, and every order is
    /// the one of a pool without hints.
    hinted: bool,
}

/// Positions a slot gets memory for at a time: a step asks before it runs, and is mostly answered without a call.
const KV_AHEAD: Position = 256;

impl HostStatePool {
    /// Allocates everything up front (ARCHITECTURE.md §6 rule 1).
    pub fn new(geom: StateGeometry, cfg: PoolConfig, backend: &mut dyn Backend) -> Result<Self, StateError> {
        Self::make(geom, cfg, None, backend)
    }

    /// The same with one pool of KV pages for all slots instead of an arena for each (ADR-017).
    /// `cfg.capacity_tokens` is then what one conversation may have at most, and takes no memory.
    pub fn shared(geom: StateGeometry, cfg: PoolConfig, pool: KvPoolConfig, backend: &mut dyn Backend) -> Result<Self, StateError> {
        Self::make(geom, cfg, Some(pool), backend)
    }

    fn make(geom: StateGeometry, cfg: PoolConfig, pool: Option<KvPoolConfig>, backend: &mut dyn Backend) -> Result<Self, StateError> {
        if geom.kv_layers > 16 {
            return Err(StateError::Exhausted("at most 16 KV layers".into()));
        }
        #[cfg(test)]
        let pool = pool.or_else(|| shared_tests::in_place_of_arenas(&cfg));
        let mut slots = vec![];
        let rb = geom.recurrent_bytes.max(1);
        let slot = |arena, ring| Slot {
            arena,
            ring,
            history: vec![],
            committed_from: 0,
            stored: 0,
            drafted: 0,
            last_used: 0,
            leased: false,
            lease: 0,
            copied: vec![],
            doubtful: false,
            turn: 0,
            first_prompt: 0,
            last_prompt: 0,
            displaced: false,
            ended_at: Duration::ZERO,
            kept: None,
        };
        for _ in 0..cfg.slots.max(1) {
            let arena = if pool.is_some() { Arena::none() } else { Arena::new(&geom, cfg.capacity_tokens, backend)? };
            let ring = backend.alloc(geom.ring_entries.max(1) as u64 * rb, MemClass::State)?;
            slots.push(slot(arena, ring));
        }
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
        let zero = if geom.recurrent_bytes > 0 { Some(backend.alloc(rb, MemClass::Scratch)?) } else { None };
        let (mut pages, mut published) = (None, 0);
        if let Some(pool) = pool {
            let points = if geom.recurrent_bytes > 0 { pool.pages().min(records.len() as u64) } else { pool.pages().min(256) };
            published = pool.published.min(points as u32) as usize;
            // One place more than there may be: a slot is emptied into it before another one is taken up.
            let behind = if published > 0 { published + 1 } else { 0 };
            pages = Some(SharedKv::new(&geom, pool.positions, cfg.capacity_tokens, slots.len() as u32, behind as u32, backend)?);
            slots.extend((0..behind).map(|_| slot(Arena::none(), Buf { dev: 0, bytes: 0, class: MemClass::State })));
        }
        let stats = PoolStats { slots: cfg.slots.max(1), checkpoint_capacity: records.len() as u32, ..Default::default() };
        Ok(HostStatePool {
            geom,
            cfg,
            anchor_interval: DEFAULT_ANCHOR_INTERVAL as Position,
            fork_threshold: DEFAULT_FORK_THRESHOLD,
            tree: Tree::new(slots.len()),
            tier: None,
            in_tier: vec![],
            slots,
            pages,
            published,
            quantum: pool.map_or(0, |pool| pool.quantum),
            publication_pending: false,
            records,
            staging,
            zero,
            clock: 0,
            stats,
            memory_fault: None,
            limits: RetentionLimits::default(),
            time: RetentionClock::monotonic(),
            hinted: false,
        })
    }

    /// Sets what the pool grants of the hints of its requests (`--cache-retention-max`): the defaults are an
    /// hour at most, five minutes for a priority without a lifetime, and half of the slots for one group.
    pub fn with_retention(mut self, limits: RetentionLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Measures the lifetime of hints by `clock` instead of the machine's: for tests, which cannot wait.
    pub fn with_retention_clock(mut self, clock: RetentionClock) -> Self {
        self.time = clock;
        self
    }

    /// The hint an idle or leased slot has, while it lives (observability and tests): its group, its priority,
    /// and how long it has left, which is the whole lifetime while its request runs.
    pub fn retention(&self, slot: SlotId) -> Option<(Option<CacheKey>, CachePriority, Duration)> {
        let now = self.now();
        let kept = self.slots.get(slot as usize)?.kept.filter(|kept| kept.lives(now))?;
        Some((kept.key, kept.priority, if kept.until == Duration::MAX { kept.ttl } else { kept.until - now }))
    }

    /// Sets the anchor spacing (`--anchor-interval`, rounded up to the 64-token grid; 0 keeps no
    /// anchors) and the share of an idle slot's history a prompt must match to reuse the slot in
    /// place (`--fork-threshold`). The defaults are 4,096 tokens and 0.5.
    pub fn with_policy(mut self, anchor_interval: u32, fork_threshold: f32) -> Self {
        self.anchor_interval = (anchor_interval as Position).div_ceil(64) * 64;
        self.fork_threshold = if fork_threshold.is_finite() { fork_threshold.max(0.0) } else { DEFAULT_FORK_THRESHOLD };
        self
    }

    /// Adds the RAM tier: `budget` bytes, allocated here, for what the slots lose. 1 GiB holds the KV
    /// rows of 180,608 tokens of NemoChonk-Nano, or fewer and GDP states of 28.4 MB. A budget of 0 is no
    /// tier, and one too small for a single restore point is an error.
    pub fn with_ram_tier(mut self, budget: u64, backend: &mut dyn Backend) -> Result<Self, StateError> {
        self.tier = Tier::new(&self.geom, budget, backend)?;
        Ok(self)
    }

    /// Reads the RAM tier's counters while an engine has the pool; `None` without a RAM tier.
    pub fn ram_tier_monitor(&self) -> Option<TierMonitor> {
        self.tier.as_ref().map(Tier::monitor)
    }

    /// The prefixes that end at a restore point of the RAM tier (observability and tests): all of them, or
    /// those with the drafter's KV rows, for a request that `drafts`. On an architecture without GDP state
    /// every part of them that starts at the first token resumes too.
    pub fn ram_tier_prefixes(&self, drafts: bool) -> Vec<Vec<TokenId>> {
        self.tree.restore_points().filter(|&n| self.tree[n].drafted || !drafts).map(|n| self.tree.prefix(n)).collect()
    }

    /// Whether prefixes resume only at GDP checkpoints (an architecture without recurrent state
    /// resumes at any position).
    fn grid(&self) -> bool {
        self.geom.recurrent_bytes > 0
    }

    fn ring_entry(&self, slot: SlotId, e: u32) -> BufSlice {
        self.slots[slot as usize].ring.slice(e as u64 * self.geom.recurrent_bytes, self.geom.recurrent_bytes)
    }

    /// The time hints are measured by. Not read before a request has given one.
    fn now(&self) -> Duration {
        if self.hinted {
            self.time.now()
        } else {
            Duration::ZERO
        }
    }

    /// Where a slot stands in the order of eviction at `now`: by its hint first, if it has one that lives,
    /// and then by when it was last used. Without hints that is the least recently used first. A slot with
    /// nothing to resume from comes before all that have something, whatever their hints. And where there are
    /// hints, a conversation at work ([`AT_WORK_FOR`]) that has lost a slot already goes after those that only wait.
    fn order(&self, slot: usize, now: Duration) -> (Standing, u64) {
        let (standing, used) = self.order_by_hints(slot, now);
        let s = &self.slots[slot];
        let at_work = s.displaced && now < s.ended_at.saturating_add(AT_WORK_FOR);
        if standing >= PLAIN && at_work && self.slots.iter().any(|s| s.kept.is_some_and(|kept| kept.holds(now))) {
            return (standing.max(AT_WORK), used);
        }
        (standing, used)
    }

    /// [`HostStatePool::order`] by hints and use alone.
    fn order_by_hints(&self, slot: usize, now: Duration) -> (Standing, u64) {
        let s = &self.slots[slot];
        let standing = if s.last_used == 0 { NOTHING_TO_LOSE } else { standing(s.kept.as_ref(), now) };
        (standing, s.last_used)
    }

    /// The slot no request holds that gives way first, other than `except`: the least recently used of those
    /// whose hints, if any, stand lowest.
    fn idle_slot(&self, except: Option<SlotId>) -> Option<SlotId> {
        let now = self.now();
        (0..self.leasable()).filter(|&i| !self.slots[i].leased && except != Some(i as SlotId)).min_by_key(|&i| self.order(i, now)).map(|i| i as SlotId)
    }

    /// The slots requests can have. What `slots` has behind them are published conversations.
    fn leasable(&self) -> usize {
        self.stats.slots as usize
    }

    /// Holds a group to the slots it may keep by its hints: of more, those of the lowest priority lose theirs, and of
    /// one priority those used longest ago. In a shared pool a published conversation counts as a slot, and a group
    /// keeps no more than half of the pages by its hints; a conversation that has more by itself keeps none.
    fn hold_to_its_share(&mut self, key: Option<CacheKey>) {
        let now = self.now();
        let mut held: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].kept.is_some_and(|kept| kept.key == key && kept.holds(now))).collect();
        held.sort_by_key(|&i| std::cmp::Reverse((self.slots[i].kept.map(|kept| kept.priority), self.slots[i].last_used)));
        for &i in held.iter().skip(self.limits.slots_per_key(self.leasable() + self.published)) {
            self.slots[i].kept = None;
        }
        let Some(kv) = &self.pages else { return };
        // A page that several of them have counts once.
        let (share, mut pages) = (kv.pages.total_pages() as usize / 2, HashSet::<u32>::new());
        for i in held {
            let has = kv.pages.page_table_slice(i as SlotId).unwrap_or_default();
            if has.len() <= share {
                pages.extend(has);
            }
            if has.len() > share || pages.len() > share {
                self.slots[i].kept = None;
            }
        }
    }

    fn exhausted(&self) -> StateError {
        StateError::Exhausted(format!("all {} slots are leased", self.leasable()))
    }

    fn find(&self, slot: SlotId, at: Position) -> Option<usize> {
        self.records.iter().position(|r| matches!(r.owner, Some(o) if o.slot == slot && o.at == at))
    }

    /// The records of a slot: `(record index, owner)`.
    fn owned(&self, slot: SlotId) -> impl Iterator<Item = (usize, Owner)> + '_ {
        self.records.iter().enumerate().filter_map(move |(i, r)| r.owner.filter(|o| o.slot == slot).map(|o| (i, o)))
    }

    /// Drops the checkpoints of a slot past `upto`.
    fn drop_checkpoints(&mut self, slot: SlotId, upto: Position) {
        for r in self.records.iter_mut() {
            if matches!(r.owner, Some(o) if o.slot == slot && o.at > upto) {
                r.owner = None;
            }
        }
    }

    /// Cuts a slot back to its first `upto` tokens.
    fn truncate(&mut self, slot: SlotId, upto: Position) {
        self.drop_checkpoints(slot, upto);
        let s = &mut self.slots[slot as usize];
        self.tree.cut(slot, upto, &s.history[..s.stored as usize]);
        s.history.truncate(upto as usize);
        if let Some(kv) = &mut self.pages {
            kv.pages.rollback_slot_to(slot, s.history.len() as Position).expect("a slot's pages end where its history does");
        }
        s.committed_from = upto;
        s.stored = s.stored.min(upto);
        s.drafted = s.drafted.min(upto);
    }

    /// Drops everything a slot caches; it becomes the first slot reused.
    fn clear_slot(&mut self, slot: SlotId) {
        self.truncate(slot, 0);
        let s = &mut self.slots[slot as usize];
        s.last_used = 0;
        s.copied.clear();
        s.doubtful = false;
        s.turn = 0;
        s.first_prompt = 0;
        s.last_prompt = 0;
        s.displaced = false;
        s.kept = None;
    }

    /// Those of `leases` that still run, each once. Of the others nobody will learn any more that they faulted.
    fn running(&self, leases: impl Iterator<Item = u64>) -> Vec<u64> {
        let mut run: Vec<u64> = leases.filter(|&l| self.slots.iter().any(|s| s.leased && s.lease == l)).collect();
        run.sort_unstable();
        run.dedup();
        run
    }

    /// Whose rows a copy out of `slot` may have.
    fn computed_by(&self, slot: SlotId) -> Vec<u64> {
        let s = &self.slots[slot as usize];
        self.running(s.copied.iter().copied().chain([s.lease]))
    }

    /// Nobody resumes from what was copied out of the slot of `lease` any more: its request has faulted.
    fn drop_copies(&mut self, lease: u64) {
        for slot in 0..self.slots.len() {
            let s = &mut self.slots[slot];
            if s.copied.contains(&lease) {
                s.doubtful = s.leased;
                if !s.leased {
                    self.clear_slot(slot as SlotId);
                }
            }
        }
        if let Some(tier) = self.tier.as_mut().filter(|_| self.in_tier.contains(&lease)) {
            tier.clear(&mut self.tree);
            self.in_tier.clear();
        }
    }

    /// The conversation of an idle slot makes way for another one. In a shared pool it is published as far as it can
    /// be resumed from: this returns where it is then. Otherwise it is gone, but for what the RAM tier takes over.
    fn make_way(&mut self, slot: SlotId, pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<Option<SlotId>, StateError> {
        let published = self.publish(slot, self.resumable(slot));
        if published.is_none() {
            self.save(slot, 0, pin, sink)?;
            self.recycle(slot);
        }
        Ok(published)
    }

    /// Prepares an idle slot for a new conversation.
    fn recycle(&mut self, slot: SlotId) {
        if !self.slots[slot as usize].history.is_empty() {
            self.stats.slots_evicted += 1;
        }
        self.clear_slot(slot);
    }

    /// Powers of two of the anchor spacing a position lies on: the coarser grids go last.
    fn anchor_level(&self, at: Position) -> u32 {
        (at / self.anchor_interval.max(1)).trailing_zeros()
    }

    fn anchor_role(&self, at: Position) -> u8 {
        if self.anchor_interval > 0 && at > 0 && at % self.anchor_interval == 0 {
            ANCHOR
        } else {
            0
        }
    }

    /// The turn, branch and anchor roles of a checkpoint at grid position `p` under this lease.
    fn roles_at(&self, lease: &SlotLease, p: Position) -> u8 {
        let l = lease.prompt_len;
        let turn = p == floor64(l) || p == floor64(l.saturating_sub(1)) || p + 1 == l || p == lease.branch;
        let branch = p == lease.branch && lease.parts;
        self.anchor_role(p) | if turn { TURN } else { 0 } | if branch { BRANCH } else { 0 }
    }

    /// The grid positions inside `(start, end]` a prefill pass over `[start, end)` has to keep,
    /// ascending: the last one of the pass (a cancelled prefill leaves its slot resumable there)
    /// and every turn and anchor position.
    fn must_keep(&self, lease: &SlotLease, start: Position, end: Position) -> Vec<Position> {
        let last = floor64(end);
        let mut out = vec![];
        let mut p = GridBitmap::first_grid(start);
        while p <= end {
            if p == last || self.roles_at(lease, p) != 0 {
                out.push(p);
            }
            p += 64;
        }
        out
    }

    /// The last grid position a repeat of a slot's last prompt can resume from: what lies before it, a prompt that parts
    /// from that one can use too.
    fn prompt_end(&self, slot: SlotId) -> Position {
        floor64(self.slots[slot as usize].last_prompt.saturating_sub(1))
    }

    /// The checkpoint a slot gives up first, `None` when it has only tails: plain turn checkpoints,
    /// oldest first, then anchors, the finest spacing first, then branch checkpoints, oldest first.
    /// After all of these comes the deepest one before the end of the slot's last prompt. A prompt that
    /// begins like that one and parts from it shortly before its end can resume from nothing nearer, and
    /// with it gone would start at the coarse anchors, or at 0.
    ///
    /// After a short answer that is the deepest one before the tails. A longer answer takes the tails along
    /// and leaves behind what is kept at the end of the prompt, where only a prompt that contains all of it
    /// can resume.
    ///
    /// With `spare`, only of those before that one: the conversation does not need them to go on.
    fn first_to_go(&self, slot: SlotId, spare: bool) -> Option<usize> {
        let prompt_end = self.prompt_end(slot);
        let others = || self.owned(slot).filter(|(_, o)| o.roles & TAIL == 0);
        let last_pre_tail = others().map(|(_, o)| o.at).filter(|&at| at < prompt_end).max();
        let order = |o: &Owner| {
            let (class, rank) = match o.roles {
                r if r & BRANCH != 0 => (2, o.turn),
                r if r & ANCHOR != 0 => (1, self.anchor_level(o.at) as u64),
                _ => (0, o.turn),
            };
            (Some(o.at) == last_pre_tail, class, rank, o.at)
        };
        others().filter(|(_, o)| !spare || Some(o.at) < last_pre_tail).min_by_key(|(_, o)| order(o)).map(|(i, _)| i)
    }

    /// Whose checkpoint goes for a new one of `slot`: the slots that have any beside their tails, in this order, each with
    /// whether it gives only what it can spare ([`HostStatePool::first_to_go`]). First everything of a low priority, then
    /// what the others can spare, as if there were no hints, and only then what they go on from. Within each the slot that
    /// gives way first comes first, and the requesting slot last.
    fn order_of_checkpoints(&self, slot: SlotId) -> Vec<(SlotId, bool)> {
        // Two walks over the checkpoints for all slots together: a shared pool keeps many conversations.
        let others = || self.records.iter().filter_map(|r| r.owner).filter(|o| o.roles & TAIL == 0);
        let mut last_pre_tail = vec![None; self.slots.len()];
        for o in others().filter(|o| o.at < self.prompt_end(o.slot)) {
            let last = &mut last_pre_tail[o.slot as usize];
            *last = (*last).max(Some(o.at));
        }
        let mut can_spare = vec![None; self.slots.len()];
        for o in others() {
            *can_spare[o.slot as usize].get_or_insert(false) |= Some(o.at) < last_pre_tail[o.slot as usize];
        }
        let now = self.now();
        let place = |(i, can_spare): (usize, Option<bool>)| {
            let (standing, used) = self.order_by_hints(i, now);
            let own = i == slot as usize;
            let (class, standing) = match can_spare? {
                _ if standing < PLAIN && !own => (0, standing),
                true => (1, PLAIN),
                false => (2, standing),
            };
            Some(((class, own, standing, used), (i as SlotId, class == 1)))
        };
        let mut order: Vec<_> = can_spare.into_iter().enumerate().filter_map(place).collect();
        order.sort_unstable();
        order.into_iter().map(|(_, slot)| slot).collect()
    }

    /// A record for a new checkpoint of `slot` with `roles`, evicting by policy; `None` when
    /// nothing may be evicted for it.
    fn free_record(&mut self, slot: SlotId, roles: u8) -> Option<usize> {
        if let Some(i) = self.records.iter().position(|r| r.owner.is_none()) {
            return Some(i);
        }
        for (s, spare) in self.order_of_checkpoints(slot) {
            // An anchor does not displace the other checkpoints of its own conversation.
            if s == slot && roles & (TAIL | TURN) == 0 {
                break;
            }
            if let Some(i) = self.first_to_go(s, spare) {
                self.records[i].owner = None;
                self.stats.checkpoints_evicted += 1;
                if s as usize >= self.leasable() {
                    // Behind its last restore point a published conversation is of no use to anybody.
                    match self.resumable(s) {
                        0 => self.clear_slot(s),
                        keep => self.truncate(s, keep),
                    }
                }
                return Some(i);
            }
        }
        if roles & TAIL != 0 {
            // A new tail first replaces the slot's own older one: the most recent grid position
            // is the one the next turn resumes from.
            if let Some((i, _)) = self.owned(slot).filter(|(_, o)| o.roles & TAIL != 0).min_by_key(|(_, o)| o.at) {
                self.records[i].owner = None;
                self.stats.checkpoints_evicted += 1;
                return Some(i);
            }
            // Tails go only with their slot: so that an active request stays resumable, the idle slot
            // that gives way first is evicted whole, whatever its hint.
            let now = self.now();
            let idle = |&s: &SlotId| s != slot && !self.slots[s as usize].leased && self.owned(s).next().is_some();
            let victim = (0..self.slots.len() as SlotId).filter(idle).min_by_key(|&s| self.order_by_hints(s as usize, now))?;
            self.stats.slots_evicted += 1;
            self.clear_slot(victim);
            return self.records.iter().position(|r| r.owner.is_none());
        }
        None
    }

    /// Stores (or re-labels) the checkpoint of `slot` at `at`, copying its state from `src`.
    fn put(&mut self, slot: SlotId, at: Position, roles: u8, src: BufSlice, sink: &mut dyn Backend) -> Result<(), StateError> {
        let turn = self.slots[slot as usize].turn;
        if let Some(i) = self.find(slot, at) {
            // The same history gives the same state (I7); the copy keeps the record current.
            if self.records[i].buf.dev != src.dev {
                sink.copy(self.records[i].buf.all(), src)?;
            }
            let o = self.records[i].owner.as_mut().unwrap();
            o.roles |= roles;
            if roles & TURN != 0 {
                o.turn = turn;
            }
            self.enforce_retention(slot);
            return Ok(());
        }
        // A new tail retires the oldest one first, so a slot rolling its tail forward reuses its
        // own record instead of evicting another conversation's checkpoint.
        if roles & TAIL != 0 {
            self.retire_tails(slot, TAILS - 1);
        }
        let Some(i) = self.free_record(slot, roles) else {
            self.stats.checkpoints_dropped += 1;
            return Ok(());
        };
        if self.records[i].buf.dev != src.dev {
            sink.copy(self.records[i].buf.all(), src)?;
        }
        self.records[i].owner = Some(Owner { slot, at, roles, turn });
        self.enforce_retention(slot);
        Ok(())
    }

    /// Keeps the tail role on the `keep` highest tail positions of a slot.
    fn retire_tails(&mut self, slot: SlotId, keep: usize) {
        let mut tails: Vec<(usize, Position)> = self.owned(slot).filter(|(_, o)| o.roles & TAIL != 0).map(|(i, o)| (i, o.at)).collect();
        tails.sort_by_key(|&(_, p)| std::cmp::Reverse(p));
        for &(i, _) in tails.iter().skip(keep) {
            self.strip(i, TAIL);
        }
    }

    /// Removes roles from a record; a record nothing asks for is freed.
    fn strip(&mut self, i: usize, roles: u8) {
        if let Some(o) = self.records[i].owner.as_mut() {
            o.roles &= !roles;
            if o.roles == 0 {
                self.records[i].owner = None;
            }
        }
    }

    /// Adds roles to the checkpoint of `slot` at `at`, if it is retained.
    fn label(&mut self, slot: SlotId, at: Position, roles: u8) {
        let turn = self.slots[slot as usize].turn;
        if let Some(i) = self.find(slot, at) {
            let o = self.records[i].owner.as_mut().unwrap();
            o.roles |= roles;
            if roles & TURN != 0 {
                o.turn = turn;
            }
        }
    }

    /// Two tails, and the turn checkpoints of the last `turn_keep` turns, branch checkpoints among them.
    fn enforce_retention(&mut self, slot: SlotId) {
        self.retire_tails(slot, TAILS);
        let (turn, keep) = (self.slots[slot as usize].turn, self.cfg.turn_keep as u64);
        let old: Vec<usize> = self.owned(slot).filter(|(_, o)| o.roles & TURN != 0 && o.turn + keep <= turn).map(|(i, _)| i).collect();
        for i in old {
            self.strip(i, TURN | BRANCH);
        }
    }

    /// Copies positions `[0, upto)` of `src`'s KV arena into `dst`, its checkpoint at `upto` into
    /// `dst`'s ring entry 0 and into a checkpoint of `dst`'s own.
    fn fork(&mut self, src: SlotId, dst: SlotId, upto: Position, sink: &mut dyn Backend) -> Result<(), StateError> {
        // Memory for the copy first, and no more: if there is none, `dst` still caches what it did.
        self.grow(dst, upto, false, Some(src), None, sink)?;
        self.make_way(dst, None, sink)?;
        // Committed positions only: the restore point lies in the history.
        let prefix = self.slots[src as usize].history[..upto as usize].to_vec();
        if let Some(kv) = &mut self.pages {
            // The same pages, but for the one the prefix ends in.
            kv.pages.fork_slot(src, dst, upto).map_err(refused)?;
            if let Err(e) = kv.own_end(dst, sink) {
                kv.pages.release_slot(dst).map_err(refused)?;
                return Err(e);
            }
        } else {
            // What the slot held is gone, and the lease begins with zeros behind what it resumes from.
            self.slots[dst as usize].arena.release_from(upto, sink)?;
            self.slots[dst as usize].arena.copy(0, &self.slots[src as usize].arena, 0, upto, sink)?;
        }
        self.refill(dst, &prefix);
        self.slots[dst as usize].copied = self.computed_by(src);
        self.slots[dst as usize].stored = self.slots[src as usize].stored.min(upto);
        self.slots[dst as usize].drafted = self.slots[src as usize].drafted.min(upto);
        if self.grid() {
            let rec = self.records[self.find(src, upto).expect("the restore point is a retained checkpoint")].buf.all();
            sink.copy(self.ring_entry(dst, 0), rec)?;
            // The fork's own checkpoint at `upto` (I4). Making room for it never evicts the slot
            // it is copied from.
            let held = std::mem::replace(&mut self.slots[src as usize].leased, true);
            let stored = self.put(dst, upto, TAIL | self.anchor_role(upto), rec, sink);
            self.slots[src as usize].leased = held;
            stored?;
        }
        self.stats.forks += 1;
        Ok(())
    }

    /// Rewinds an idle slot to `upto`: its checkpoint there goes into ring entry 0 and everything
    /// later is dropped.
    fn rewind(&mut self, slot: SlotId, upto: Position, sink: &mut dyn Backend) -> Result<(), StateError> {
        self.save(slot, upto, None, sink)?;
        if self.grid() {
            let rec = self.records[self.find(slot, upto).expect("the restore point is a retained checkpoint")].buf.all();
            sink.copy(self.ring_entry(slot, 0), rec)?;
        }
        self.truncate(slot, upto);
        // The lease begins with zeros behind what it resumes from: nothing of the turns that went on from here.
        self.slots[slot as usize].arena.release_from(upto, sink)?;
        if let Some(kv) = &mut self.pages {
            kv.own_end(slot, sink)?;
        }
        self.label(slot, upto, TAIL);
        self.stats.in_place += 1;
        Ok(())
    }

    /// The history of a slot goes on with `tokens`, whose state was copied into it.
    fn refill(&mut self, slot: SlotId, tokens: &[TokenId]) {
        let s = &mut self.slots[slot as usize];
        s.history.extend_from_slice(tokens);
        s.committed_from = s.history.len() as Position;
        s.stored = s.committed_from;
    }

    // ---- the prefix tree and the RAM tier --------------------------------------------------------

    /// Everything the prefix cache in RAM knows about a prompt. A request that `drafts` resumes within the
    /// drafter's KV rows.
    fn lookup(&mut self, prompt: &[TokenId], drafts: bool) -> Lookup {
        for (i, s) in self.slots.iter().enumerate() {
            self.tree.sync(i as SlotId, &s.history);
        }
        let limit = (prompt.len() as Position).saturating_sub(1);
        let path = self.tree.walk(prompt);
        let now = self.now();
        let mut found = Lookup { now, ..Lookup::default() };
        // Leased slots are looked at too: their committed prefix is shared by forking.
        for ((i, s), (shared, restore)) in self.slots.iter().enumerate().zip(self.offers(prompt, &path, drafts)) {
            found.shared.push(shared);
            if let Some(restore) = restore {
                let m = Match { slot: i as SlotId, shared, restore, leased: s.leased, order: self.order(i, now) };
                if found.slot.is_none_or(|b| m.rank() > b.rank()) {
                    found.slot = Some(m);
                }
            }
        }
        let mut in_tier = (0, false);
        if let Some(tier) = &self.tier {
            (found.tier, found.tier_shared) = tier.find(&self.tree, &path, prompt, limit, drafts);
            // Where the prompt parts from a history is a matter of its tokens, here as in the slots: for that,
            // strips without the drafter's rows count as well.
            let shared = if drafts { tier.find(&self.tree, &path, prompt, limit, false).1 } else { found.tier_shared };
            in_tier = (shared, tier.goes_on(&self.tree, &path, prompt, shared));
        }
        found.longest = found.shared.iter().copied().max().unwrap_or(0).max(in_tier.0);
        // A slot at work goes on with tokens it does not have yet.
        let goes_on = |(s, &shared): (&Slot, &Position)| shared == found.longest && (s.leased || s.history.len() as Position > shared);
        found.parts = self.slots.iter().zip(&found.shared).any(goes_on) || in_tier == (found.longest, true);
        let whole = &path[..found.longest as usize / STRIP];
        let mut known = Known::new(found.longest, found.parts, self.tree.lost_after(whole, prompt));
        known.alike = whole.is_empty() && self.tree.alike_after_first(prompt);
        found.known = Some(known);
        found
    }

    /// For each slot the tokens a prompt shares with it, and where it can resume from it, if anywhere. `path` is the
    /// prompt's walk through the tree.
    fn offers(&self, prompt: &[TokenId], path: &[NodeId], drafts: bool) -> Vec<(Position, Option<Position>)> {
        // At least one prompt token is always recomputed: the last one's logits are needed.
        let last = (prompt.len() as Position).saturating_sub(1);
        let mut offers = Vec::with_capacity(self.slots.len());
        let mut limits = Vec::with_capacity(self.slots.len());
        for (i, s) in self.slots.iter().enumerate() {
            let strips = self.tree.shared_strips(i as SlotId, path) * STRIP;
            let shared = (strips + common(&s.history[strips..], &prompt[strips..])) as Position;
            let limit = shared.min(last).min(if drafts { s.drafted } else { shared });
            offers.push((shared, Some(limit).filter(|&at| at > 0 && !self.grid())));
            limits.push(limit);
        }
        if self.grid() {
            // One walk over the checkpoints for all of them: a shared pool keeps many conversations.
            for o in self.records.iter().filter_map(|r| r.owner).filter(|o| o.at <= limits[o.slot as usize]) {
                let restore = &mut offers[o.slot as usize].1;
                *restore = (*restore).max(Some(o.at));
            }
        }
        for (offer, _) in offers.iter_mut().zip(&self.slots).filter(|(_, s)| s.doubtful) {
            offer.1 = None;
        }
        offers
    }

    /// Whether a prompt that shares `shared` tokens with an idle slot continues its conversation: it
    /// contains what the conversation started with, and enough of its history.
    fn continues(&self, slot: SlotId, shared: Position) -> bool {
        let s = &self.slots[slot as usize];
        let len = s.history.len() as Position;
        shared > 0 && shared >= s.first_prompt.min(len) && shared as f64 >= self.fork_threshold as f64 * len as f64
    }

    /// Whether a child with a prompt of `len` tokens leaves the conversation of `slot`, which waits for it, where it is: a hint
    /// protects that one, and what the fork needs is free or comes from others that give way before it. `pages` is what it has to
    /// have in a shared pool, and `source` what it shares pages with there, if anything. Memory on demand is taken here.
    fn spare_parent(
        &mut self,
        slot: SlotId,
        len: Position,
        now: Duration,
        pages: u32,
        source: Option<Source>,
        sink: &mut dyn Backend,
    ) -> Result<bool, StateError> {
        let parent = &self.slots[slot as usize];
        if parent.leased || !parent.kept.is_some_and(|k| k.holds(now)) {
            return Ok(false);
        }
        let Some(other) = self.idle_slot(Some(slot)) else { return Ok(false) };
        if self.order(other as usize, now) >= self.order(slot as usize, now) || self.grid() && !self.spares_a_record(slot, other, now) {
            return Ok(false);
        }
        if let Some(kv) = &self.pages {
            // Of a lower rank: within one, `make_room` does not go by the order alone.
            let rank = |i: SlotId| self.order(i as usize, now).0 .0;
            let goes = |&i: &SlotId| !self.slots[i as usize].leased && !self.slots[i as usize].history.is_empty() && rank(i) < rank(slot);
            let going: Vec<SlotId> = (0..self.slots.len() as SlotId).filter(goes).collect();
            if kv.lacking(pages, source, &kv.going(source, &going)) > 0 {
                return Ok(false);
            }
        } else {
            match self.slots[other as usize].arena.ensure_positions(len, sink) {
                Err(BackendError::OutOfMemory(_)) => return Ok(false),
                asked => asked?,
            }
        }
        if let Some(kept) = &mut self.slots[slot as usize].kept {
            kept.spared = true;
        }
        Ok(true)
    }

    /// `prompt` goes on with a conversation that a child has left in its slot, and has another slot: a child's has as much of
    /// it, and the pool took that one. Nobody comes back for the first, so its hint ends.
    fn let_go_of_the_spared(&mut self, prompt: &[TokenId]) {
        let gone = |&i: &SlotId| {
            let s = &self.slots[i as usize];
            !s.leased && s.kept.is_some_and(|kept| kept.spared) && self.continues(i, common(&s.history, prompt) as Position)
        };
        let gone: Vec<SlotId> = (0..self.slots.len() as SlotId).filter(gone).collect();
        for i in gone {
            self.slots[i as usize].kept = None;
        }
    }

    /// Whether the checkpoint of a fork into `other` costs neither the conversation of `slot` nor one that goes after it what a
    /// next turn needs: [`HostStatePool::free_record`] as it will find things then.
    fn spares_a_record(&self, slot: SlotId, other: SlotId, now: Duration) -> bool {
        // What `other` has comes free, unless its conversation is published with it.
        if self.records.iter().any(|r| r.owner.is_none_or(|o| self.published == 0 && o.slot == other)) {
            return true;
        }
        let before = |i: SlotId| self.order_by_hints(i as usize, now) < self.order_by_hints(slot as usize, now);
        if let Some(&(i, spare)) = self.order_of_checkpoints(self.vacant().unwrap_or(other)).first() {
            return spare || before(i);
        }
        // With nothing but tails an idle slot goes whole.
        let idle = |&i: &SlotId| !self.slots[i as usize].leased && self.owned(i).next().is_some();
        (0..self.slots.len() as SlotId).filter(idle).any(before)
    }

    /// The idle slot whose conversation `prompt` continues, if any, and how much of what the RAM tier has up to
    /// `hit` is in it already.
    fn own(&self, hit: Hit, found: &Lookup, drafts: bool) -> Option<Source> {
        let slot = (0..self.slots.len() as SlotId)
            .filter(|&s| !self.slots[s as usize].leased && self.continues(s, found.shared[s as usize]))
            .max_by_key(|&s| (found.shared[s as usize], std::cmp::Reverse(self.slots[s as usize].last_used)))?;
        // The rows of what the slot shares with the prompt are there already, the drafter's as far as it has them.
        let at = found.shared[slot as usize].min(hit.at);
        let at = if drafts { at.min(self.slots[slot as usize].drafted) } else { at };
        Some(Source { slot, at, in_place: true })
    }

    /// Resumes `prompt` from the RAM tier, in the idle slot whose conversation it continues ([`Self::own`]), else in
    /// the least recently used one. Returns the slot.
    fn unpack(&mut self, prompt: &[TokenId], hit: Hit, own: Option<Source>, found: &Lookup, sink: &mut dyn Backend) -> Result<SlotId, StateError> {
        let (slot, from) = match own {
            Some(own) => {
                let slot = self.bring(own.slot, Some(hit.node), sink)?;
                self.save(slot, own.at, Some(hit.node), sink)?;
                self.truncate(slot, own.at);
                (slot, own.at)
            }
            None => {
                let slot = self.idle_slot(None).ok_or_else(|| self.exhausted())?;
                self.make_way(slot, Some(hit.node), sink)?;
                self.slots[slot as usize].first_prompt = prompt.len() as Position;
                (slot, 0)
            }
        };
        self.slots[slot as usize].arena.release_from(from, sink)?;
        self.grow(slot, hit.at, false, None, Some(hit.node), sink)?;
        if let Some(kv) = &mut self.pages {
            kv.own_end(slot, sink)?;
            kv.pages.prepare_append(slot, hit.at - from).map_err(refused)?;
        }
        let ring = self.grid().then(|| self.ring_entry(slot, 0));
        if let Some(tier) = &mut self.tier {
            let s = &mut self.slots[slot as usize];
            let rows = self.pages.as_ref().map_or(Rows::flat(&s.arena), |kv| kv.rows(slot));
            let drafted = tier.load(&mut self.tree, hit, from, rows, ring, sink)?;
            if s.drafted == from {
                s.drafted = drafted;
            }
            tier.resumed(hit.at - found.slot.map_or(0, |m| m.restore));
        }
        if let Some(kv) = &mut self.pages {
            kv.pages.append(slot, hit.at - from).map_err(refused)?;
        }
        self.refill(slot, &prompt[from as usize..hit.at as usize]);
        self.slots[slot as usize].copied = self.running(self.slots[slot as usize].copied.iter().chain(&self.in_tier).copied());
        if let Some(state) = ring {
            // The slot's own checkpoint where it resumes (I4), as after a fork.
            self.put(slot, hit.at, TAIL | self.anchor_role(hit.at), state, sink)?;
        }
        Ok(slot)
    }

    /// Hands the RAM tier the restore points an idle slot loses when only its first `keep` tokens
    /// stay: the turn checkpoints, the anchors, and the deepest one, where the next turn would have
    /// resumed. The deepest goes first and has its room first; from the others, first the shallowest,
    /// so that each is weighed against the one before it. `pin` is what the tier must not give up for
    /// them.
    fn save(&mut self, slot: SlotId, keep: Position, pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<(), StateError> {
        if self.tier.is_none() {
            return Ok(());
        }
        let mut lost: Vec<(Position, Option<BufSlice>)> = vec![];
        if self.grid() {
            let mut points: Vec<(Position, u8, BufSlice)> =
                self.owned(slot).filter(|(_, o)| o.at > keep).map(|(i, o)| (o.at, o.roles, self.records[i].buf.all())).collect();
            points.sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
            lost.extend(points.first().map(|p| (p.0, Some(p.2))));
            lost.extend(points.iter().skip(1).rev().filter(|p| p.1 & (TURN | ANCHOR) != 0).map(|p| (p.0, Some(p.2))));
        } else {
            let stored = self.slots[slot as usize].stored;
            lost.extend((stored > keep).then_some((stored, None)));
        }
        let now = self.now();
        let (Some(tier), false) = (&mut self.tier, lost.is_empty()) else { return Ok(()) };
        let s = &self.slots[slot as usize];
        debug_assert!(lost.iter().all(|l| l.0 <= s.history.len() as Position), "a checkpoint of tokens the slot does not have");
        self.tree.sync(slot, &s.history);
        let path = self.tree.path(slot).to_vec();
        let rows = self.pages.as_ref().map_or(Rows::flat(&s.arena), |kv| kv.rows(slot));
        let losing = Losing { path: &path, history: &s.history, drafted: s.drafted, rows, kept: s.kept, now };
        tier.save(&mut self.tree, &losing, &lost, pin, sink)?;
        // Also if the tier had all of these: for the drafter's rows it may have copied its strips of them once more.
        self.in_tier = self.running(self.in_tier.iter().copied().chain(self.computed_by(slot)));
        Ok(())
    }

    /// Whether the ring holds a whole state after exactly `[0, at)` ([`StatePool::store_checkpoint`]).
    fn is_whole(&self, lease: &SlotLease, at: Position) -> bool {
        let s = &self.slots[lease.slot as usize];
        let len = s.history.len() as Position;
        let whole = at % 64 == 0 || at == len && (at + 1 == lease.prompt_len || at == lease.restored_to);
        at > s.committed_from && at <= len && whole
    }

    // ---- memory on demand ------------------------------------------------------------------------

    /// What a release could not give back, once.
    fn memory_fault(&mut self) -> Result<(), StateError> {
        self.memory_fault.take().map_or(Ok(()), |e| Err(e.into()))
    }

    /// Gives positions `[0, upto)` of a slot their memory, and with `ahead` some more while there is plenty.
    /// If the machine has none, idle slots give theirs, one at a time from the least recently used: not `slot`,
    /// nor `spare`, which is being copied from. `pin` is what the RAM tier must not give up for what they had cached. A slot
    /// that is refused is as it was.
    fn grow(
        &mut self,
        slot: SlotId,
        upto: Position,
        ahead: bool,
        spare: Option<SlotId>,
        pin: Option<NodeId>,
        sink: &mut dyn Backend,
    ) -> Result<(), StateError> {
        let upto = upto.min(self.cfg.capacity_tokens);
        let arena = &self.slots[slot as usize].arena;
        if !arena.on_demand() || upto <= arena.committed() {
            return Ok(());
        }
        let ahead = if ahead { (upto.div_ceil(KV_AHEAD) * KV_AHEAD).min(self.cfg.capacity_tokens) } else { upto };
        loop {
            let arena = &mut self.slots[slot as usize].arena;
            let took = match arena.ensure_positions(ahead, sink) {
                // No more than is needed, then.
                Err(BackendError::OutOfMemory(_)) if ahead > upto => arena.ensure_positions(upto, sink),
                took => took,
            };
            match took {
                Err(BackendError::OutOfMemory(bytes)) => {
                    if !self.reclaim(&[Some(slot), spare], pin, sink)? {
                        self.stats.kv_growth_refused += 1;
                        return Err(BackendError::OutOfMemory(bytes).into());
                    }
                }
                took => return Ok(took?),
            }
        }
    }

    /// Takes the memory of the idle slot that has any and gives way first ([`HostStatePool::order`]), but for
    /// `except`, and with it what the slot cached: the RAM tier keeps its restore points, if there is one, but gives up
    /// `pin` for none of them. Returns whether there was such a slot. A hint does not hold memory back from a request that
    /// needs it.
    fn reclaim(&mut self, except: &[Option<SlotId>], pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<bool, StateError> {
        let idle = |&i: &usize| !self.slots[i].leased && self.slots[i].arena.committed() > 0 && !except.contains(&Some(i as SlotId));
        let now = self.now();
        let Some(victim) = (0..self.slots.len()).filter(idle).min_by_key(|&i| self.order(i, now)) else { return Ok(false) };
        self.save(victim as SlotId, 0, pin, sink)?;
        self.recycle(victim as SlotId);
        self.slots[victim].arena.release_from(0, sink)?;
        self.stats.kv_slots_reclaimed += 1;
        Ok(true)
    }

    // ---- a shared pool of pages --------------------------------------------------------------------

    /// A place for one more published conversation. There is always one between two leases.
    fn vacant(&self) -> Option<SlotId> {
        (self.leasable()..self.slots.len()).find(|&i| self.slots[i].history.is_empty()).map(|i| i as SlotId)
    }

    /// Publishes the first `keep` tokens of an idle slot's conversation, if there are any and there is a place.
    fn publish(&mut self, slot: SlotId, keep: Position) -> Option<SlotId> {
        let to = self.vacant().filter(|_| keep > 0)?;
        self.truncate(slot, keep);
        self.carry(slot, to);
        self.publication_pending = true;
        Some(to)
    }

    /// The conversation of `from`, which no request holds, is that of `to` from now on, which has none: its
    /// history, its pages and its checkpoints. Nothing is copied.
    fn carry(&mut self, from: SlotId, to: SlotId) {
        let (a, b) = (from as usize, to as usize);
        debug_assert!(!self.slots[a].leased && !self.slots[b].leased && self.slots[b].history.is_empty());
        for owner in self.records.iter_mut().filter_map(|r| r.owner.as_mut()).filter(|o| o.slot == from) {
            owner.slot = to;
        }
        self.tree.carry(from, to);
        self.slots.swap(a, b);
        // The ring is the slot's, whoever has the slot.
        (self.slots[a].ring, self.slots[b].ring) = (self.slots[b].ring, self.slots[a].ring);
        if let Some(kv) = &mut self.pages {
            let len = self.slots[b].history.len() as Position;
            let moved = kv.pages.fork_slot(from, to, len).and_then(|_| kv.pages.release_slot(from));
            moved.expect("an empty place takes a conversation up");
        }
    }

    /// The idle conversation of `slot` in a slot that a request can have: where it is, or, if it is a published
    /// one, in the idle slot that gives way first.
    fn bring(&mut self, slot: SlotId, pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<SlotId, StateError> {
        if (slot as usize) < self.leasable() {
            return Ok(slot);
        }
        let to = self.idle_slot(None).ok_or_else(|| self.exhausted())?;
        self.make_way(to, pin, sink)?;
        self.carry(slot, to);
        Ok(to)
    }

    /// An idle conversation is given up whole, wherever it is. The RAM tier takes over what it can.
    fn give_up(&mut self, slot: SlotId, pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<(), StateError> {
        self.save(slot, 0, pin, sink)?;
        self.recycle(slot);
        self.stats.pages.evicted += 1;
        Ok(())
    }

    /// Target five records per leasable slot (two at the prompt boundary, one earlier and two tails).
    /// Published conversations may need up to two thirds of the records, within what that leaves.
    /// Spare checkpoints can still use the remaining space.
    fn published_hold_too_many(&self, published: usize) -> bool {
        if published == 0 || !self.grid() {
            return false;
        }
        let (records, slots) = (self.records.len(), self.leasable());
        let limit = (records * 2 / 3).min(records.saturating_sub((TAILS + 3) * slots));
        // Every published history has a restore point. In particular a zero limit needs no record scan.
        if published > limit {
            return true;
        }
        // As in first_to_go, count the tails and all other records from prompt_end on. The deepest
        // earlier non-tail costs exactly one more per conversation with any. Only its existence matters
        // here. Count a record with several roles just once.
        let mut earlier = HashSet::new();
        let needed = |o: &Owner| o.slot as usize >= slots && (o.roles & TAIL != 0 || o.at >= self.prompt_end(o.slot) || earlier.insert(o.slot));
        self.records.iter().filter_map(|r| r.owner).filter(needed).nth(limit).is_some()
    }

    /// The pages a request of `prompt` tokens is to have before it starts: those of its prompt and of the first
    /// token after it, and a quantum of its answer, as far as one conversation can have that many.
    fn pages_to_start(&self, prompt: Position) -> u32 {
        let Some(kv) = &self.pages else { return 0 };
        let (least, most) = (SharedKv::pages_of(prompt + 1), kv.pages.total_pages().min(SharedKv::pages_of(self.cfg.capacity_tokens)));
        least.max(least.saturating_add(self.quantum).min(most))
    }

    /// Sees to it that a slot can get `pages`, those among them that it takes over from `source`. For that, idle
    /// conversations other than `source` are given up in their order ([`HostStatePool::order`]), but for those
    /// that free no page even if all of them go. Of two of the same rank, one that frees pages by itself goes
    /// first. If that cannot be enough, nothing is given up, and the answer is no.
    fn make_room(&mut self, pages: u32, source: Option<Source>, pin: Option<NodeId>, sink: &mut dyn Backend) -> Result<bool, StateError> {
        let now = self.now();
        loop {
            let Some(kv) = &self.pages else { return Ok(true) };
            // With no source prefix, the first check cannot reclaim a page. Count only unreserved
            // free pages, without building and scanning a zero-filled vector for the whole pool.
            let fits = match source {
                None => pages <= kv.pages.available_pages(),
                Some(_) => kv.lacking(pages, source, &kv.going(source, &[])) == 0,
            };
            if fits {
                return Ok(true);
            }
            let idle = |&i: &SlotId| !self.slots[i as usize].leased && !self.slots[i as usize].history.is_empty() && source.is_none_or(|s| s.slot != i);
            let idle: Vec<SlotId> = (0..self.slots.len() as SlotId).filter(idle).collect();
            let going = kv.going(source, &idle);
            if kv.lacking(pages, source, &going) > 0 {
                return Ok(false);
            }
            let order = |&i: &SlotId| {
                let ((rank, until), used) = self.order(i as usize, now);
                (rank, !kv.frees(i, source, &going).1, until, used)
            };
            let Some(victim) = idle.into_iter().filter(|&i| kv.frees(i, source, &going).0).min_by_key(order) else { return Ok(false) };
            self.give_up(victim, pin, sink)?;
        }
    }

    /// [`StatePool::acquire_for`] in a shared pool: a slot that begins with the longest cached prefix, and has the
    /// pages the request needs to start. Returns the slot, where it resumes, and what the prompt shares with
    /// what it was restored from. If the pages are not to be had, everything is as it was.
    fn acquire_pages(
        &mut self,
        prompt: &[TokenId],
        deeper: Option<Hit>,
        found: &Lookup,
        drafts: bool,
        fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<(SlotId, Position, Position), StateError> {
        let l = prompt.len() as Position;
        let pages = self.pages_to_start(l);
        let first = self.idle_slot(None).ok_or_else(|| self.exhausted())?;
        let mut source = match (deeper, found.slot) {
            (Some(hit), _) => self.own(hit, found, drafts),
            (None, Some(m)) => {
                // In place as everywhere: the prompt continues the conversation, or that would go anyway. With
                // room to publish it, it does not.
                let other = self.idle_slot(Some(m.slot));
                let goes_anyway = || self.vacant().is_none() && other.is_none_or(|o| self.order(o as usize, found.now) >= m.order);
                Some(Source { slot: m.slot, at: m.restore, in_place: !m.leased && (self.continues(m.slot, m.shared) || goes_anyway()) })
            }
            (None, None) => None,
        };
        if let Some(s) = source.filter(|s| s.in_place && fork_parent) {
            // What comes from the RAM tier has pages of its own in another slot.
            let fork = deeper.is_none().then_some(Source { in_place: false, ..s });
            if self.spare_parent(s.slot, l, found.now, pages, fork, sink)? {
                source = fork;
            }
        }
        let pin = deeper.map(|hit| hit.node);
        if !self.make_room(pages, source, pin, sink)? {
            // Without the pages of what goes on from the prefix, then: that conversation ends there.
            let last = source.as_mut().filter(|s| !s.in_place && !self.slots[s.slot as usize].leased);
            let possible = last.map(|s| s.in_place = true).is_some() && self.make_room(pages, source, pin, sink)?;
            if !possible {
                let available = self.pages.as_ref().map_or(0, |kv| kv.pages.available_pages());
                return Err(StateError::NoPages { needed: pages, available });
            }
        }
        let taken = match (deeper, found.slot, source) {
            (Some(hit), ..) => (self.unpack(prompt, hit, source, found, sink)?, hit.at, found.tier_shared),
            (None, Some(m), Some(Source { in_place: true, .. })) => {
                let continues = self.continues(m.slot, m.shared);
                let slot = self.bring(m.slot, None, sink)?;
                self.rewind(slot, m.restore, sink)?;
                if !continues {
                    self.slots[slot as usize].first_prompt = l;
                }
                (slot, m.restore, m.shared)
            }
            (None, Some(m), _) => {
                // The only idle slot may be the one with the prefix: its conversation is published first.
                let dst = self.idle_slot(Some(m.slot)).unwrap_or(m.slot);
                let keep = self.resumable(m.slot).max(m.restore);
                let src = if dst == m.slot { self.publish(dst, keep).ok_or_else(|| self.exhausted())? } else { m.slot };
                self.fork(src, dst, m.restore, sink)?;
                self.slots[dst as usize].first_prompt = l;
                // The source was useful: it is not the next one to go, and it is older than its fork.
                self.slots[src as usize].last_used = self.clock;
                self.clock += 1;
                (dst, m.restore, m.shared)
            }
            (None, None, _) => {
                let slot = self.idle_slot(None).unwrap_or(first);
                self.start_cold(slot, l, sink)?;
                (slot, 0, 0)
            }
        };
        // Only publication can increase either count. Finish any fork or restore before removing its source.
        // Keep the flag set across an error so the next successful admission will check again.
        if self.publication_pending {
            let now = self.now();
            let behind = self.leasable()..self.slots.len();
            let mut count = behind.clone().filter(|&i| !self.slots[i].history.is_empty()).count();
            while count > self.published || self.published_hold_too_many(count) {
                let live = behind.clone().filter(|&i| !self.slots[i].history.is_empty());
                let Some(victim) = live.min_by_key(|&i| self.order(i, now)) else { break };
                self.give_up(victim as SlotId, None, sink)?;
                count -= 1;
            }
            self.publication_pending = false;
        }
        if let Some(kv) = &mut self.pages {
            let slot = taken.0;
            kv.publish_table(slot, sink)?;
            let has = kv.pages.slot_pages(slot).map_err(refused)?;
            kv.pages.reserve(slot, pages.saturating_sub(has)).map_err(refused)?;
        }
        Ok(taken)
    }

    /// [`StatePool::ensure_kv`] in a shared pool. A slot that has used up what it was promised is promised
    /// another quantum, or as much as it needs now.
    fn map_pages(&mut self, slot: SlotId, upto: Position, sink: &mut dyn Backend) -> Result<(), StateError> {
        let upto = upto.min(self.cfg.capacity_tokens);
        let Some(kv) = &self.pages else { return Ok(()) };
        let (len, has) = (kv.pages.slot_len(slot).map_err(refused)?, kv.pages.slot_pages(slot).map_err(refused)?);
        let reserved = kv.pages.slot_reserved(slot).map_err(refused)?;
        let needed = SharedKv::pages_of(upto).saturating_sub(has);
        if needed == 0 {
            return Ok(());
        }
        if needed > reserved {
            let left = SharedKv::pages_of(self.cfg.capacity_tokens).saturating_sub(has);
            let quantum = needed.max(self.quantum.min(left));
            let more = [quantum, needed].map(|pages| pages - reserved);
            let more = if self.make_room(more[0], None, None, sink)? {
                more[0]
            } else if self.make_room(more[1], None, None, sink)? {
                more[1]
            } else {
                self.stats.kv_growth_refused += 1;
                let available = self.pages.as_ref().map_or(0, |kv| kv.pages.available_pages() + reserved);
                return Err(StateError::NoPages { needed, available });
            };
            if let Some(kv) = &mut self.pages {
                kv.pages.reserve(slot, more).map_err(refused)?;
            }
        }
        let Some(kv) = &mut self.pages else { return Ok(()) };
        if let Some(cow) = kv.pages.prepare_append(slot, upto - len).map_err(refused)?.cow {
            kv.copy_page(cow, len % PAGE, sink)?;
        }
        Ok(kv.publish_table(slot, sink)?)
    }

    /// The rows of a slot, by position, wherever they lie (tests).
    #[cfg(test)]
    fn rows(&self, slot: SlotId) -> Rows<'_> {
        self.pages.as_ref().map_or(Rows::flat(&self.slots[slot as usize].arena), |kv| kv.rows(slot))
    }

    /// A slot begins an empty conversation: zero state.
    fn start_cold(&mut self, slot: SlotId, prompt: Position, sink: &mut dyn Backend) -> Result<(), StateError> {
        self.make_way(slot, None, sink)?;
        self.slots[slot as usize].arena.release_from(0, sink)?;
        self.slots[slot as usize].first_prompt = prompt;
        if let Some(zero) = self.zero {
            sink.copy(self.ring_entry(slot, 0), zero.slice(0, self.geom.recurrent_bytes))?;
        }
        self.stats.cold += 1;
        Ok(())
    }

    /// How much of an idle slot a later request can resume from: on the grid, up to its deepest checkpoint;
    /// without GDP state, as far as requests that store have computed it.
    fn resumable(&self, slot: SlotId) -> Position {
        let s = &self.slots[slot as usize];
        let len = s.history.len() as Position;
        if self.grid() {
            self.owned(slot).map(|(_, o)| o.at).filter(|&at| at <= len).max().unwrap_or(0)
        } else {
            s.stored.min(len)
        }
    }
}

/// What the prefix cache in RAM knows about a prompt.
#[derive(Default)]
struct Lookup {
    /// Leading tokens it shares with every slot.
    shared: Vec<Position>,
    /// The best slot to resume from, if any can be.
    slot: Option<Match>,
    /// The deepest restore point of the RAM tier, and the tokens it shares with what is there: for a request
    /// that drafts, with the drafter's rows.
    tier: Option<Hit>,
    tier_shared: Position,
    /// The most it shares with any of them, whatever rows they have, and whether one that shares as much
    /// goes on after that, where the prompt goes its own way.
    longest: Position,
    parts: bool,
    /// The same for the record of the request, and what of the prompt was there once.
    known: Option<Known>,
    /// The time by the pool's clock at which the slots stood as their matches say.
    now: Duration,
}

/// A slot whose history shares a resumable prefix with the prompt.
#[derive(Clone, Copy)]
struct Match {
    slot: SlotId,
    /// Common prefix of the prompt and the slot's history.
    shared: Position,
    restore: Position,
    leased: bool,
    /// Where it stands in the order of eviction ([`HostStatePool::order`]).
    order: (Standing, u64),
}

impl Match {
    /// The largest restore point wins; then an idle slot, the longer shared prefix, and the slot
    /// that gives way first: the least recently used one (the one in-place reuse costs least).
    fn rank(&self) -> (Position, bool, Position, std::cmp::Reverse<(Standing, u64)>) {
        (self.restore, !self.leased, self.shared, std::cmp::Reverse(self.order))
    }
}

impl StatePool for HostStatePool {
    fn geometry(&self) -> &StateGeometry {
        &self.geom
    }

    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend) -> Result<SlotLease, StateError> {
        self.acquire_with(prompt, policy, drafts, false, sink)
    }

    fn acquire_with(
        &mut self,
        prompt: &[TokenId],
        policy: CachePolicy,
        drafts: bool,
        fork_parent: bool,
        sink: &mut dyn Backend,
    ) -> Result<SlotLease, StateError> {
        self.memory_fault()?;
        self.clock += 1;
        let l = prompt.len() as Position;
        let stores = policy == CachePolicy::UseAndStore;
        let found = if policy == CachePolicy::Bypass { Lookup::default() } else { self.lookup(prompt, drafts) };
        // Out of the RAM tier only what no slot has as far: a slot costs less to copy or nothing.
        let deeper = found.tier.filter(|hit| found.slot.is_none_or(|m| hit.at > m.restore));
        let (slot, restored_to, shared_prefix) = match (deeper, found.slot) {
            _ if self.pages.is_some() => self.acquire_pages(prompt, deeper, &found, drafts, fork_parent, sink)?,
            (Some(hit), _) => {
                let mut own = self.own(hit, &found, drafts);
                if let Some(s) = own.filter(|_| fork_parent) {
                    if self.spare_parent(s.slot, l, found.now, 0, None, sink)? {
                        own = None;
                    }
                }
                (self.unpack(prompt, hit, own, &found, sink)?, hit.at, found.tier_shared)
            }
            (None, Some(m)) => {
                let other = self.idle_slot(Some(m.slot));
                // In place: the prompt continues this slot's conversation, or the slot is the one a
                // new conversation would evict anyway — nothing is gained by copying out of it.
                let continues = self.continues(m.slot, m.shared);
                let evicted_anyway = other.is_none_or(|o| self.order(o as usize, found.now) >= m.order);
                let fork = fork_parent && self.spare_parent(m.slot, l, found.now, 0, None, sink)?;
                if !m.leased && (continues && !fork || evicted_anyway) {
                    self.rewind(m.slot, m.restore, sink)?;
                    if !continues {
                        self.slots[m.slot as usize].first_prompt = l;
                    }
                    (m.slot, m.restore, m.shared)
                } else {
                    let dst = other.ok_or_else(|| self.exhausted())?;
                    match self.fork(m.slot, dst, m.restore, sink) {
                        // No memory for a copy, whatever the idle slots gave. The prefix is used where it
                        // lies, then, and the conversation that went on from it ends there.
                        Err(StateError::Backend(BackendError::OutOfMemory(_))) if !m.leased => {
                            self.rewind(m.slot, m.restore, sink)?;
                            self.slots[m.slot as usize].first_prompt = l;
                            (m.slot, m.restore, m.shared)
                        }
                        forked => {
                            forked?;
                            self.slots[dst as usize].first_prompt = l;
                            // The source was useful: it is not the next slot to evict, and it is older
                            // than its fork.
                            self.slots[m.slot as usize].last_used = self.clock;
                            self.clock += 1;
                            (dst, m.restore, m.shared)
                        }
                    }
                }
            }
            (None, None) => {
                // Cold: the least recently used idle slot, zero state.
                let slot = self.idle_slot(None).ok_or_else(|| self.exhausted())?;
                self.start_cold(slot, l, sink)?;
                (slot, 0, 0)
            }
        };
        let s = &mut self.slots[slot as usize];
        s.last_used = self.clock;
        // The clock moves with every lease.
        (s.leased, s.lease) = (true, self.clock);
        // A slot has the hint of the request that last used it: this one's, once the pool is told.
        s.kept = None;
        if stores {
            s.turn += 1;
            s.last_prompt = l;
        }
        s.displaced |= found.known.is_some_and(|known| known.lost_most(l));
        if !drafts && shared_prefix == restored_to {
            // The drafter's row of a position is made with the token after it. Where the prompt leaves what
            // it resumes from, the last one is not its own, and this request makes none.
            s.drafted = s.drafted.min(restored_to.saturating_sub(1));
        }
        if stores && !fork_parent {
            self.let_go_of_the_spared(prompt);
        }
        self.stats.restored_tokens += restored_to;
        let from = match deeper {
            Some(_) => RestoreSource::Ram,
            None if restored_to > 0 => RestoreSource::Slot,
            None => RestoreSource::Nothing,
        };
        // Where the prompt leaves the closest cached history. If it resumes from there, that checkpoint
        // may be a mere tail, and gone two grid positions later.
        let branch = if stores && self.grid() { floor64(found.longest.min(l.saturating_sub(1))) } else { 0 };
        let lease =
            SlotLease { slot, restored_to, shared_prefix, from, known: found.known, ring_base: 0, prompt_len: l, policy, branch, parts: found.parts, drafts };
        if stores && restored_to > 0 {
            // The restore point may be this request's own prompt-end turn checkpoint, or its branch checkpoint.
            let roles = self.roles_at(&lease, restored_to) & (TURN | BRANCH);
            self.label(slot, restored_to, roles);
            self.enforce_retention(slot);
        }
        Ok(lease)
    }

    fn initial_positions(&self, prompt: Position) -> Position {
        (self.pages_to_start(prompt) as Position * PAGE).min(self.cfg.capacity_tokens)
    }

    fn beyond_slots(&self, prompt: &[TokenId], at: Position, drafts: bool) -> Option<Position> {
        let limit = (prompt.len() as Position).saturating_sub(1);
        let path = self.tree.walk(prompt);
        let in_tier = self.tier.as_ref().and_then(|tier| tier.find(&self.tree, &path, prompt, limit, drafts).0).map(|hit| hit.at);
        let published = || self.offers(prompt, &path, drafts).into_iter().skip(self.leasable()).filter_map(|o| o.1).max();
        in_tier.max(if self.published > 0 { published() } else { None }).filter(|&p| p > at)
    }

    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position) {
        let s = &mut self.slots[lease.slot as usize];
        s.committed_from = s.history.len() as Position;
        s.history.extend_from_slice(tokens);
        assert_eq!(s.history.len() as Position, upto, "history must equal the committed length");
        if let Some(kv) = &mut self.pages {
            kv.pages.append(lease.slot, tokens.len() as u64).expect("a slot has the pages of its rows, and to itself, before they are written");
        }
        if lease.drafts {
            debug_assert_eq!(s.drafted, s.committed_from, "a request that drafts has the drafter's rows of its prefix");
            s.drafted = upto;
        }
    }

    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32 {
        let end = lease.prompt_len.min(start + max_rows as Position);
        if !self.grid() || !lease.stores() || end <= start {
            return end.saturating_sub(start) as u32;
        }
        let must = self.must_keep(lease, start, end);
        let end = if must.len() > MAX_PASS_CHECKPOINTS { must[MAX_PASS_CHECKPOINTS - 1] } else { end };
        (end - start) as u32
    }

    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap {
        if !self.grid() || !lease.stores() {
            return GridBitmap(0);
        }
        let end = start + len as Position;
        let last = floor64(end);
        let mut want = self.must_keep(lease, start, end);
        if want.len() > MAX_PASS_CHECKPOINTS {
            // A caller that did not plan its passes with `prefill_pass_rows`: the last position of
            // the pass first, then turns, then anchors from the coarsest grid down.
            want.sort_by_key(|&p| {
                let roles = self.roles_at(lease, p);
                std::cmp::Reverse((p == last, roles & TURN != 0, if roles & ANCHOR != 0 { self.anchor_level(p) + 1 } else { 0 }, p))
            });
            want.truncate(MAX_PASS_CHECKPOINTS);
        } else if want.len() < MAX_PASS_CHECKPOINTS && last >= 64 && last - 64 > start && !want.contains(&(last - 64)) {
            // Room left: the second tail.
            want.push(last - 64);
        }
        let g0 = GridBitmap::first_grid(start);
        GridBitmap(want.iter().fold(0u128, |bits, &p| bits | 1 << ((p - g0) / 64)))
    }

    fn store_checkpoint(
        &mut self,
        lease: &mut SlotLease,
        at: Position,
        kind: CheckpointKind,
        ring_entry: u8,
        sink: &mut dyn Backend,
    ) -> Result<(), StateError> {
        if !self.grid() || !lease.stores() {
            return Ok(());
        }
        if !self.is_whole(lease, at) {
            self.stats.checkpoints_refused += 1;
            return Ok(());
        }
        let role = match kind {
            CheckpointKind::Tail => TAIL,
            CheckpointKind::Turn => TURN,
            CheckpointKind::Anchor => ANCHOR,
        };
        let src = self.ring_entry(lease.slot, ring_entry as u32);
        self.put(lease.slot, at, role | self.roles_at(lease, at), src, sink)
    }

    fn checkpoint_staging(&self) -> Dev {
        self.staging.map_or(0, |b| b.dev)
    }

    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend) -> Result<(), StateError> {
        let Some(staging) = self.staging else { return Ok(()) };
        let rb = self.geom.recurrent_bytes;
        let n = positions.len().min(MAX_PASS_CHECKPOINTS.saturating_sub(record));
        let from = self.slots[lease.slot as usize].history.len() as Position;
        // Ascending: the last two are the slot's most recent grid positions, its tails.
        for (k, &p) in positions.iter().enumerate().take(n) {
            // What the scan wrote: whole states on the grid, within this pass over the prompt.
            if p % 64 != 0 || p <= from || p > lease.prompt_len {
                self.stats.checkpoints_refused += 1;
                continue;
            }
            let tail = if k + TAILS >= n { TAIL } else { 0 };
            self.put(lease.slot, p, tail | self.roles_at(lease, p), staging.slice((record + k) as u64 * rb, rb), sink)?;
        }
        Ok(())
    }

    fn release(&mut self, lease: SlotLease, outcome: Outcome) {
        let slot = lease.slot;
        self.slots[slot as usize].leased = false;
        if let Some(kv) = &mut self.pages {
            // What it was promised, and the pages it had for rows that were never committed.
            let len = self.slots[slot as usize].history.len() as Position;
            let settled = kv.pages.unreserve(slot).and_then(|_| kv.pages.rollback_slot_to(slot, len));
            settled.expect("a slot's pages end where its history does");
        }
        if outcome == Outcome::Faulted {
            self.drop_copies(self.slots[slot as usize].lease);
        }
        if outcome == Outcome::Faulted || self.slots[slot as usize].doubtful {
            self.clear_slot(slot);
            return;
        }
        let len = self.slots[slot as usize].history.len() as Position;
        // Those of a pass whose commit never came.
        self.drop_checkpoints(slot, len);
        if lease.stores() {
            self.slots[slot as usize].stored = len;
            // The response end of this turn: regenerate, edit and branch resume from it.
            self.label(slot, floor64(len), TURN);
            self.enforce_retention(slot);
        }
        // Nothing here can be resumed: the client left before a row was computed, or the request was to store nothing.
        if lease.policy == CachePolicy::Bypass || if self.grid() { self.owned(slot).next().is_none() } else { len == 0 } {
            // So there is nothing for a hint to keep, and the next cold start takes this slot. Only a conversation that
            // is too short for a checkpoint waits for its turn.
            self.slots[slot as usize].kept = None;
            if len == 0 || lease.policy != CachePolicy::UseAndStore {
                self.slots[slot as usize].last_used = 0;
            }
        }
        // The lifetime of a hint begins when its request has ended.
        let now = self.now();
        self.slots[slot as usize].ended_at = now;
        if let Some(kept) = &mut self.slots[slot as usize].kept {
            kept.ended(now);
        }
        // Only now is it known how many pages the conversation holds.
        if let Some(kept) = self.slots[slot as usize].kept.filter(|kept| self.pages.is_some() && kept.priority != CachePriority::Low) {
            self.hold_to_its_share(kept.key);
        }
    }

    fn retain(&mut self, lease: &SlotLease, hint: &CacheRetention) {
        // A request that leaves nothing to resume from has nothing to keep.
        let kept = self.limits.grant(hint).filter(|_| lease.policy != CachePolicy::Bypass);
        self.hinted |= kept.is_some();
        self.slots[lease.slot as usize].kept = kept;
        if let Some(kept) = kept.filter(|kept| kept.priority != CachePriority::Low) {
            self.hold_to_its_share(kept.key);
        }
    }

    fn ensure_kv(&mut self, lease: &SlotLease, upto: Position, backend: &mut dyn Backend) -> Result<(), StateError> {
        self.memory_fault()?;
        if self.pages.is_some() {
            return self.map_pages(lease.slot, upto, backend);
        }
        self.grow(lease.slot, upto, true, None, None, backend)
    }

    fn release_with_backend(&mut self, lease: SlotLease, outcome: Outcome, backend: &mut dyn Backend) {
        let (slot, stores, bypass) = (lease.slot, lease.stores(), lease.policy == CachePolicy::Bypass);
        self.release(lease, outcome);
        if !self.slots[slot as usize].arena.on_demand() {
            return;
        }
        // After a fault the slot is empty by now. A request that stored for others leaves all it committed;
        // one that did not, what the slot could be resumed from before it came, and a cold one nothing.
        let len = self.slots[slot as usize].history.len() as Position;
        let keep = match (stores, bypass) {
            (true, _) => len,
            (false, true) => 0,
            (false, false) => self.resumable(slot),
        };
        if keep < len {
            self.truncate(slot, keep);
        }
        if keep == 0 {
            // Nothing here can be resumed: the next cold start takes this slot, not one that caches.
            self.slots[slot as usize].last_used = 0;
        }
        if let Err(e) = self.slots[slot as usize].arena.release_from(keep, backend) {
            self.memory_fault.get_or_insert(e);
        }
    }

    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView {
        let s = &self.slots[lease.slot as usize];
        let mut v = SpkSlotView {
            ring: s.ring.dev,
            capacity_tokens: self.cfg.capacity_tokens,
            kv_layers: self.geom.kv_layers as u32,
            ring_entries: self.geom.ring_entries as u32,
            recurrent_bytes: self.geom.recurrent_bytes,
            ..Default::default()
        };
        if let Some(kv) = &self.pages {
            v.page_table = kv.table(lease.slot);
        }
        for (i, [rows, keys]) in self.pages.as_ref().map_or(&s.arena, SharedKv::arena).layers.iter().enumerate() {
            v.kv_rows[i] = rows.dev;
            v.index_keys[i] = keys.dev;
        }
        v
    }

    fn stats(&self) -> PoolStats {
        let mut s = self.stats.clone();
        for o in self.records.iter().filter_map(|r| r.owner) {
            s.checkpoints += 1;
            match o.kind() {
                CheckpointKind::Tail => s.tail_checkpoints += 1,
                CheckpointKind::Turn => s.turn_checkpoints += 1,
                CheckpointKind::Anchor => s.anchor_checkpoints += 1,
            }
        }
        let used = |slots: &[Slot]| slots.iter().filter(|s| !s.history.is_empty()).count() as u32;
        s.slots_used = used(&self.slots[..self.leasable()]);
        s.slots_leased = self.slots.iter().filter(|s| s.leased).count() as u32;
        let per_pos = self.slots.first().map_or(0, |s| s.arena.position_bytes());
        s.kv_bytes_used = self.slots.iter().map(|x| x.history.len() as u64).sum::<u64>() * per_pos;
        s.kv_bytes_reserved = self.slots.len() as u64 * self.cfg.capacity_tokens * per_pos;
        s.kv_bytes_committed = self.slots.iter().map(|x| x.arena.committed()).sum::<u64>() * per_pos;
        if let Some(kv) = &self.pages {
            let named = kv.pages.stats();
            let idle: Vec<SlotId> = (0..self.slots.len()).filter(|&i| !self.slots[i].leased).map(|i| i as SlotId).collect();
            let going = kv.going(None, &idle);
            let count = |of: &dyn Fn(u32, u32) -> bool| going.iter().zip(0..).filter(|&(&n, page)| of(n, kv.pages.refcount(page))).count() as u32;
            s.pages = PageStats {
                total: named.total_pages,
                per_slot: SharedKv::pages_of(self.cfg.capacity_tokens),
                free: named.free_pages,
                reserved: named.reserved_pages,
                shared: count(&|_, names| names > 1),
                idle: count(&|idle, names| names > 0 && idle == names),
                peak: named.peak_used_pages,
                copies: named.cow_copies,
                published: used(&self.slots[self.leasable()..]),
                evicted: s.pages.evicted,
            };
            s.kv_bytes_used = kv.pages.used_pages() as u64 * kv.page_bytes();
            s.kv_bytes_reserved = named.total_pages as u64 * kv.page_bytes();
            s.kv_bytes_committed = s.kv_bytes_reserved;
        }
        s.ring_bytes = self.slots.iter().map(|x| x.ring.bytes).sum();
        s.checkpoint_bytes = s.checkpoints as u64 * self.geom.recurrent_bytes;
        s.tier = self.tier.as_ref().map(Tier::stats).unwrap_or_default();
        s
    }

    fn history(&self, slot: SlotId) -> Vec<TokenId> {
        self.slots.get(slot as usize).map(|s| s.history.clone()).unwrap_or_default()
    }

    fn drafted(&self, slot: SlotId) -> Position {
        self.slots.get(slot as usize).map_or(0, |s| s.drafted)
    }

    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)> {
        let mut v: Vec<_> = self.owned(slot).map(|(i, o)| (o.at, o.kind(), self.records[i].buf.dev)).collect();
        v.sort_by_key(|c| c.0);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::ReferenceBackend;
    use CheckpointKind::{Anchor, Tail, Turn};

    const RB: u64 = 256;

    fn geom() -> StateGeometry {
        StateGeometry { kv_layers: 1, kv_row_bytes: 72, index_key_bytes: 20, recurrent_bytes: RB, checkpoint_grid: 64, ring_entries: 4 }
    }

    fn pool(b: &mut ReferenceBackend, budget_records: u64) -> HostStatePool {
        HostStatePool::new(geom(), PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: budget_records * RB, turn_keep: 8 }, b).unwrap()
    }

    /// Writes the KV rows of a slot's first positions, wherever they lie.
    fn write_rows(p: &HostStatePool, lease: &SlotLease, bytes: &[u8], b: &mut ReferenceBackend) {
        for (at, place, n) in p.rows(lease.slot).runs(0, bytes.len() as u64 / 72) {
            b.write(p.slot_view(lease).kv_rows[0] + place * 72, &bytes[at as usize * 72..][..n as usize * 72]).unwrap();
        }
    }

    /// The KV rows of a slot's first positions.
    fn read_rows(p: &HostStatePool, slot: SlotId, positions: u64, b: &ReferenceBackend) -> Vec<u8> {
        let rows = p.rows(slot);
        rows.runs(0, positions).iter().flat_map(|&(_, place, n)| b.mem().read(rows.arena.layers[0][0].dev + place * 72, n as usize * 72).unwrap()).collect()
    }

    /// `n` tokens of stream `id`: streams share no token.
    fn seq(id: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| id * 100_000 + i).collect()
    }

    fn cat(parts: &[&[u32]]) -> Vec<u32> {
        parts.concat()
    }

    /// Commits `tokens` up to `at`, unless the slot is that far already, and stores a checkpoint there.
    fn reach(p: &mut HostStatePool, lease: &mut SlotLease, tokens: &[u32], at: Position, kind: CheckpointKind, b: &mut ReferenceBackend) {
        let from = p.history(lease.slot).len();
        if from < at as usize {
            p.ensure_kv(lease, at, b).unwrap();
            p.commit(lease, &tokens[from..at as usize], at);
        }
        p.store_checkpoint(lease, at, kind, 0, b).unwrap();
    }

    /// A stand-in for the model: the GDP state after tokens `[0, p)` is a fingerprint of them.
    fn state_of(tokens: &[u32]) -> Vec<u8> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in tokens {
            h = (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        (0..RB).map(|i| (h.rotate_left((i % 64) as u32) as u8) ^ i as u8).collect()
    }

    /// Drives a pool the way the engine does (acquire, planned prefill passes with staged
    /// checkpoints, one commit per decode step with a tail checkpoint on the grid, release), with
    /// fingerprint states so every retained checkpoint can be checked against its history (I7).
    struct Sim {
        b: ReferenceBackend,
        p: HostStatePool,
        max_rows: u32,
        /// Whether its requests draft.
        drafts: bool,
    }

    struct Ran {
        slot: SlotId,
        restored: Position,
        shared: Position,
        passes: Vec<(Position, u32)>,
    }

    impl Sim {
        fn new(slots: u32, records: u64, turn_keep: u32) -> Sim {
            Sim::of(PoolConfig { slots, capacity_tokens: 8192, checkpoint_budget: records * RB, turn_keep })
        }

        /// With slots for the contexts agents bring: 129 × 1,024 tokens.
        fn long(slots: u32, records: u64) -> Sim {
            Sim::of(PoolConfig { slots, capacity_tokens: 132_096, checkpoint_budget: records * RB, turn_keep: 8 })
        }

        fn of(cfg: PoolConfig) -> Sim {
            let mut b = ReferenceBackend::new();
            let p = HostStatePool::new(geom(), cfg, &mut b).unwrap();
            Sim { b, p, max_rows: 8192, drafts: true }
        }

        fn policy(mut self, anchor_interval: u32, fork_threshold: f32) -> Sim {
            self.p = self.p.with_policy(anchor_interval, fork_threshold);
            self
        }

        fn ram_tier(mut self, budget: u64) -> Sim {
            self.p = self.p.with_ram_tier(budget, &mut self.b).unwrap();
            self
        }

        fn read(&self, dev: Dev) -> Vec<u8> {
            self.b.mem().read(dev, RB as usize).unwrap()
        }

        /// Restoring and Prefilling.
        fn open(&mut self, prompt: &[u32], policy: CachePolicy) -> (SlotLease, Ran) {
            let mut lease = self.p.acquire_for(prompt, policy, self.drafts, &mut self.b).unwrap();
            let (r, l) = (lease.restored_to, prompt.len() as Position);
            assert!(r < l && r % 64 == 0, "restore point {r} of a {l}-token prompt");
            assert_eq!(self.p.history(lease.slot), prompt[..r as usize], "the slot holds exactly the restored prefix");
            if r > 0 {
                assert_eq!(self.read(self.p.ring_entry(lease.slot, lease.ring_base).dev), state_of(&prompt[..r as usize]), "restored state");
            }
            let mut passes = vec![];
            let mut s = r;
            while s < l {
                let len = self.p.prefill_pass_rows(&lease, s, self.max_rows);
                assert!((1..=self.max_rows).contains(&len) && s + len as Position <= l);
                let positions = self.p.wanted_checkpoints(&lease, s, len).positions(s);
                assert!(positions.len() <= MAX_PASS_CHECKPOINTS);
                for (k, &p) in positions.iter().enumerate() {
                    assert!(p > s && p <= s + len as Position);
                    self.b.write(self.p.checkpoint_staging() + k as u64 * RB, &state_of(&prompt[..p as usize])).unwrap();
                }
                self.p.absorb_checkpoints(&mut lease, &positions, &mut self.b).unwrap();
                self.p.ensure_kv(&lease, s + len as Position, &mut self.b).unwrap();
                self.p.commit(&mut lease, &prompt[s as usize..s as usize + len as usize], s + len as Position);
                passes.push((s, len));
                s += len as Position;
            }
            let ran = Ran { slot: lease.slot, restored: r, shared: lease.shared_prefix, passes };
            (lease, ran)
        }

        /// Decoding and Finalizing: every response token but the last is fed back and committed.
        fn close(&mut self, mut lease: SlotLease, prompt: &[u32], response: &[u32], outcome: Outcome) {
            let mut history = prompt.to_vec();
            for &t in &response[..response.len().saturating_sub(1)] {
                history.push(t);
                let n = history.len() as Position;
                self.p.ensure_kv(&lease, n, &mut self.b).unwrap();
                self.p.commit(&mut lease, &[t], n);
                if n % 64 == 0 {
                    let entry = (n / 64 % 4) as u8;
                    self.b.write(self.p.ring_entry(lease.slot, entry as u32).dev, &state_of(&history)).unwrap();
                    self.p.store_checkpoint(&mut lease, n, CheckpointKind::Tail, entry, &mut self.b).unwrap();
                }
            }
            self.p.release(lease, outcome);
            self.check();
        }

        /// One stored request; returns what the lease restored.
        fn turn(&mut self, prompt: &[u32], response: &[u32]) -> Ran {
            let (lease, ran) = self.open(prompt, CachePolicy::UseAndStore);
            self.close(lease, prompt, response, Outcome::Ok);
            ran
        }

        /// I7 for every retained checkpoint, and the budget.
        fn check(&self) {
            let st = self.p.stats();
            assert!(st.checkpoints <= st.checkpoint_capacity, "{st:?}");
            assert_eq!(st.checkpoints, st.tail_checkpoints + st.turn_checkpoints + st.anchor_checkpoints);
            for slot in 0..st.slots {
                let h = self.p.history(slot);
                for (p, _, dev) in self.p.checkpoints(slot) {
                    assert!(p >= 64 && p % 64 == 0 && p as usize <= h.len(), "slot {slot}: checkpoint {p} of {} tokens", h.len());
                    assert_eq!(self.read(dev), state_of(&h[..p as usize]), "I7: slot {slot}, checkpoint {p}");
                }
            }
        }

        fn at(&self, slot: SlotId) -> Vec<Position> {
            self.p.checkpoints(slot).iter().map(|c| c.0).collect()
        }

        fn kinds(&self, slot: SlotId) -> Vec<(Position, CheckpointKind)> {
            self.p.checkpoints(slot).iter().map(|c| (c.0, c.1)).collect()
        }

        fn branch_checkpoints(&self, slot: SlotId) -> Vec<Position> {
            self.p.owned(slot).filter(|(_, o)| o.roles & BRANCH != 0).map(|(_, o)| o.at).collect()
        }
    }

    #[test]
    fn wanted_checkpoints_are_the_turn_and_the_last_two_grid_positions() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt: Vec<u32> = (0..300).collect();
        let lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        // Pass [0, 300): grid 64…256; turn = 256, tails = 192, 256.
        assert_eq!(p.wanted_checkpoints(&lease, 0, 300).positions(0), vec![192, 256]);
        // A pass that is not the last one keeps its own last two grid positions.
        assert_eq!(p.wanted_checkpoints(&lease, 0, 200).positions(0), vec![128, 192]);
        // Bypass and use-only store nothing.
        for policy in [CachePolicy::Bypass, CachePolicy::UseOnly] {
            let mut b = ReferenceBackend::new();
            let mut p = pool(&mut b, 8);
            let lease = p.acquire(&prompt, policy, &mut b).unwrap();
            assert_eq!(p.wanted_checkpoints(&lease, 0, 300), GridBitmap(0));
        }
    }

    #[test]
    fn a_retained_checkpoint_is_restored_in_place() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt: Vec<u32> = (0..100).collect();
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((lease.restored_to, lease.from), (0, RestoreSource::Nothing));
        // Pretend prefill left a recognisable state in ring entry 1 and commit the prompt.
        let ring1 = p.ring_entry(lease.slot, 1);
        b.write(ring1.dev, &[7u8; 256]).unwrap();
        p.ensure_kv(&lease, 100, &mut b).unwrap();
        p.commit(&mut lease, &prompt, 100);
        p.store_checkpoint(&mut lease, 64, CheckpointKind::Tail, 1, &mut b).unwrap();
        let slot = lease.slot;
        p.release(lease, Outcome::Ok);
        // A prompt extending the history resumes at 64, with the state copied into entry 0.
        let mut longer = prompt.clone();
        longer.extend(500..520);
        let l2 = p.acquire(&longer, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((l2.slot, l2.restored_to, l2.shared_prefix, l2.from), (slot, 64, 100, RestoreSource::Slot));
        assert_eq!(b.mem().read(p.ring_entry(slot, 0).dev, 256).unwrap(), vec![7u8; 256]);
        assert_eq!(p.history(slot).len(), 64);
        assert_eq!((p.stats().in_place, p.stats().cold, p.stats().restored_tokens), (1, 1, 64));
        // A faulted lease evicts the slot.
        p.release(l2, Outcome::Faulted);
        assert!(p.history(slot).is_empty() && p.checkpoints(slot).is_empty());
    }

    #[test]
    fn leased_slots_are_never_handed_out_twice() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let a = p.acquire(&[1; 10], CachePolicy::Bypass, &mut b).unwrap();
        let c = p.acquire(&[1; 10], CachePolicy::Bypass, &mut b).unwrap();
        assert_ne!(a.slot, c.slot);
        assert_eq!(p.stats().slots_leased, 2);
        assert!(matches!(p.acquire(&[1; 10], CachePolicy::Bypass, &mut b), Err(StateError::Exhausted(_))));
        assert_ne!(p.slot_view(&a).ring, p.slot_view(&c).ring, "each slot has its own GDP ring");
        p.release(a, Outcome::Ok);
        assert_eq!(p.stats().slots_leased, 1);
        assert!(p.acquire(&[1; 10], CachePolicy::Bypass, &mut b).is_ok());
    }

    /// The pool that tests put around another to give its slots a page table (ADR-017, stage 1).
    #[test]
    fn a_tabled_pool_adds_the_table_to_a_slot_record_and_changes_nothing_else() {
        use crate::testing::{PageOrder, PageTabledPool};
        let mut b = ReferenceBackend::new();
        let mut plain = pool(&mut b, 8);
        let lease = plain.acquire(&[1; 10], CachePolicy::Bypass, &mut b).unwrap();
        let want = plain.slot_view(&lease);
        assert_eq!(want.page_table == 0, plain.pages.is_none(), "a pool of arenas names no table");
        // 1,024 positions are four pages.
        assert_eq!(PageOrder::InOrder.table(4), [0, 1, 2, 3]);
        let shuffled = PageOrder::Shuffled(5).table(64);
        assert!(shuffled != PageOrder::InOrder.table(64) && shuffled == PageOrder::Shuffled(5).table(64));
        assert_eq!(shuffled.iter().copied().collect::<std::collections::BTreeSet<u32>>().len(), 64, "a permutation");
        let tabled = PageTabledPool::new(Box::new(plain), 1024, PageOrder::Shuffled(9), &mut b).unwrap();
        let got = tabled.slot_view(&lease);
        assert!(got.page_table != 0);
        assert_eq!(SpkSlotView { page_table: want.page_table, ..got }, want);
        let mut raw = [0u8; 16];
        b.read(got.page_table, &mut raw).unwrap();
        let held: Vec<u32> = raw.chunks_exact(4).map(|e| u32::from_le_bytes(e.try_into().unwrap())).collect();
        assert_eq!(held, tabled.table());
        assert_eq!(held, PageOrder::Shuffled(9).table(4));
    }

    #[test]
    fn a_busy_slots_prefix_is_forked_with_its_kv_rows_and_checkpoint() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt: Vec<u32> = (0..100).collect();
        let mut a = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        p.ensure_kv(&a, 100, &mut b).unwrap();
        write_rows(&p, &a, &[9u8; 64 * 72], &mut b);
        b.write(p.ring_entry(a.slot, 1).dev, &[5u8; 256]).unwrap();
        p.commit(&mut a, &prompt, 100);
        p.store_checkpoint(&mut a, 64, CheckpointKind::Tail, 1, &mut b).unwrap();
        // `a` is still leased: a second request with the same prefix forks it.
        let mut longer = prompt.clone();
        longer.extend(200..210);
        let f = p.acquire(&longer, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_ne!(f.slot, a.slot);
        assert_eq!((f.restored_to, f.shared_prefix), (64, 100));
        assert_eq!(read_rows(&p, f.slot, 64, &b), vec![9u8; 64 * 72]);
        assert_eq!(b.mem().read(p.ring_entry(f.slot, 0).dev, 256).unwrap(), vec![5u8; 256]);
        assert_eq!(p.history(f.slot), prompt[..64].to_vec());
        assert_eq!(p.history(a.slot), prompt, "the source keeps its history");
        assert_eq!(p.stats().forks, 1);
        // The fork owns a copy of the checkpoint it resumed from (I4 for the new slot).
        let (at, _, dev) = p.checkpoints(f.slot)[0];
        assert_eq!((at, b.mem().read(dev, 256).unwrap()), (64, vec![5u8; 256]));
        assert_ne!(dev, p.checkpoints(a.slot)[0].2);
    }

    #[test]
    fn retention_keeps_two_tails_and_the_budget_evicts_other_slots_first() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 4);
        let mut a = p.acquire(&[1; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        for at in [64, 128, 192] {
            reach(&mut p, &mut a, &[1; 1024], at, Tail, &mut b);
        }
        assert_eq!(p.checkpoints(a.slot).iter().map(|c| c.0).collect::<Vec<_>>(), vec![128, 192]);
        reach(&mut p, &mut a, &[1; 1024], 256, Turn, &mut b);
        reach(&mut p, &mut a, &[1; 1024], 320, Turn, &mut b);
        assert_eq!(p.stats().checkpoints, 4);
        let sa = a.slot;
        p.release(a, Outcome::Ok);
        let mut c = p.acquire(&[2; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        assert_ne!(c.slot, sa);
        reach(&mut p, &mut c, &[2; 1024], 64, Tail, &mut b);
        // The oldest turn checkpoint of the other slot made room; its tails survive.
        let left: Vec<_> = p.checkpoints(sa).iter().map(|x| x.0).collect();
        assert_eq!(left, vec![128, 192, 320]);
        assert_eq!(p.stats().checkpoints_evicted, 1);
    }

    /// E-9 (restore point): the largest checkpoint at or below `min(H, prompt.len − 1)`.
    #[test]
    fn the_restore_point_is_the_largest_checkpoint_within_the_shared_prefix() {
        let mut s = Sim::new(1, 64, 8);
        let (prompt, response) = (seq(1, 100), seq(2, 40));
        let first = s.turn(&prompt, &response);
        assert_eq!((first.restored, first.shared, first.passes.clone()), (0, 0, vec![(0, 100)]));
        // 100 prompt tokens and 39 fed-back response tokens: the turn checkpoint of the prompt end
        // and the tail the decode reached.
        assert_eq!(s.p.history(0).len(), 139);
        assert_eq!(s.kinds(0), vec![(64, Tail), (128, Tail)]);
        // The next turn extends the conversation: it resumes at floor64(139).
        let next = cat(&[&prompt, &response, &seq(3, 10)]);
        let ran = s.turn(&next, &seq(4, 5));
        assert_eq!((ran.restored, ran.shared, ran.passes), (128, 139, vec![(128, 22)]));
        // The same prompt again: the last prompt token is always recomputed.
        let ran = s.turn(&next, &seq(5, 5));
        assert_eq!((ran.restored, ran.shared), (128, 150));
        // A prompt that ends on the grid cannot resume at its own end.
        let on_grid = seq(6, 192);
        assert_eq!(s.turn(&on_grid, &seq(7, 3)).restored, 0);
        assert_eq!(s.at(0), vec![128, 192]);
        let ran = s.turn(&on_grid, &seq(7, 3));
        assert_eq!((ran.restored, ran.shared, ran.passes), (128, 192, vec![(128, 64)]));
        // Fewer than 64 shared tokens: nothing to resume from.
        let short = cat(&[&on_grid[..50], &seq(8, 100)]);
        let ran = s.turn(&short, &seq(9, 3));
        assert_eq!((ran.restored, ran.shared), (0, 0));
        assert_eq!(s.p.stats().slots_evicted, 2, "the single slot was recycled for each new conversation");
    }

    /// E-9 (tail recompute, G-K1): every turn of a growing conversation recomputes at most 63
    /// tokens plus the tokens added since the previous turn.
    #[test]
    fn a_growing_conversation_recomputes_at_most_63_tokens_plus_the_new_ones() {
        let mut s = Sim::new(2, 64, 8);
        s.max_rows = 96;
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |n: u64| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (rng >> 33) % n
        };
        let mut prompt = seq(1, 37);
        let mut context_len = 0u64;
        for turn in 0..24u32 {
            let response = seq(100 + turn, 1 + next(150) as usize);
            let ran = s.turn(&prompt, &response);
            let l = prompt.len() as u64;
            let added = l - context_len;
            assert!(l - ran.restored <= 63 + added, "turn {turn}: recomputed {} of {l} tokens, {added} new", l - ran.restored);
            assert_eq!(ran.restored, floor64(context_len), "turn {turn}");
            assert_eq!(ran.passes.iter().map(|p| p.1 as u64).sum::<u64>(), l - ran.restored);
            assert_eq!(ran.slot, 0, "the conversation stays in its slot");
            context_len = l + response.len() as u64 - 1;
            assert_eq!(s.p.history(0).len() as u64, context_len);
            // I4: a checkpoint at floor64(context_len).
            assert!(context_len < 64 || s.at(0).contains(&floor64(context_len)), "turn {turn}: {:?}", s.at(0));
            prompt = cat(&[&prompt, &response, &seq(200 + turn, 1 + next(40) as usize)]);
        }
        assert_eq!((s.p.stats().forks, s.p.stats().cold, s.p.stats().in_place), (0, 1, 23));
    }

    /// E-9 (fork vs in place): a prompt that shares less than `fork_threshold` of an idle slot's
    /// history gets its own slot; one that continues the conversation reuses the slot.
    #[test]
    fn fork_threshold_decides_between_in_place_and_fork() {
        let mut s = Sim::new(3, 64, 8);
        let sys = seq(1, 200);
        let a = cat(&[&sys, &seq(2, 400)]);
        assert_eq!(s.turn(&a, &seq(3, 20)).slot, 0);
        // A second conversation with the same system prompt: no checkpoint lies inside the shared
        // 200 tokens yet, so it starts cold in a free slot — and keeps a checkpoint at the grid
        // position where it left the first one.
        let b = cat(&[&sys, &seq(4, 300)]);
        let ran = s.turn(&b, &seq(5, 20));
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 0, 0));
        assert_eq!(s.kinds(1), vec![(192, Turn), (448, Tail), (512, Tail)]);
        // A third one resumes from that checkpoint. It shares 200 of the second conversation's
        // 519 tokens — less than half — so the prefix is forked into the free slot.
        let c = cat(&[&sys, &seq(6, 100)]);
        let ran = s.turn(&c, &seq(7, 20));
        assert_eq!((ran.slot, ran.restored, ran.shared, ran.passes), (2, 192, 200, vec![(192, 108)]));
        assert_eq!(s.p.stats().forks, 1);
        assert_eq!(s.p.history(1).len(), 519, "the source conversation is untouched");
        assert_eq!(s.kinds(1), vec![(192, Turn), (448, Tail), (512, Tail)]);
        assert_eq!(s.kinds(2), vec![(192, Tail), (256, Tail)]);
        // The second conversation continues: all 519 tokens are shared, so it is reused in place.
        let b2 = cat(&[&b, &seq(5, 20), &seq(8, 10)]);
        let ran = s.turn(&b2, &seq(9, 4));
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 512, 519));
        assert_eq!(s.p.history(1).len(), 533);
        // Its last message is edited: 525 of its 533 tokens are shared — in place.
        let edited = cat(&[&b2[..525], &seq(10, 30)]);
        let ran = s.turn(&edited, &seq(11, 80));
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 512, 525));
        assert_eq!(s.at(1), vec![192, 448, 512, 576]);
        // A regeneration of its first turn shares the whole first prompt, 500 of 634 tokens: in
        // place, and the checkpoints after the restore point are dropped.
        let ran = s.turn(&b, &seq(12, 4));
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 448, 500));
        assert_eq!(s.at(1), vec![192, 448]);
        assert_eq!((s.p.stats().forks, s.p.stats().in_place, s.p.stats().cold), (1, 3, 2));
    }

    /// E-9 (fork vs in place), SPEC user story 35: a prompt that does not contain the prompt a
    /// slot's conversation started with is another conversation — it is forked even when the
    /// shared system prompt is most of that slot's history.
    #[test]
    fn conversations_that_share_a_long_system_prompt_do_not_rewind_each_other() {
        let mut s = Sim::new(3, 64, 8);
        let sys = seq(1, 1000);
        let mut a = cat(&[&sys, &seq(2, 100)]);
        let mut b = cat(&[&sys, &seq(3, 120)]);
        assert_eq!(s.turn(&a, &seq(4, 30)).slot, 0);
        // 1,000 of slot 0's 1,129 tokens are shared, far above the threshold — still a fork
        // (here a cold start: slot 0 kept no checkpoint inside the system prompt).
        let ran = s.turn(&b, &seq(5, 30));
        assert_eq!((ran.slot, ran.restored), (1, 0));
        // The two conversations alternate; each turn recomputes only its own tail.
        for turn in 0..6u32 {
            for (slot, conversation) in [(0, &mut a), (1, &mut b)] {
                let context_len = s.p.history(slot).len() as u64;
                let last = *s.p.history(slot).last().unwrap();
                assert_eq!(conversation.len() as u64 + 29, context_len);
                // The previous response (its fed-back tokens are in the history) and a new message.
                let response: Vec<u32> = s.p.history(slot)[conversation.len()..].to_vec();
                *conversation = cat(&[conversation, &response, &[last + 1], &seq(100 + 10 * turn + slot, 15)]);
                let ran = s.turn(conversation, &seq(200 + 10 * turn + slot, 30));
                assert_eq!((ran.slot, ran.restored), (slot, floor64(context_len)), "turn {turn} of conversation {slot}");
            }
        }
        // A third conversation forks the system prompt from the slot that kept a checkpoint in it.
        let ran = s.turn(&cat(&[&sys, &seq(9, 50)]), &seq(10, 5));
        assert_eq!((ran.slot, ran.restored, ran.shared), (2, 960, 1000));
        assert_eq!((s.p.stats().forks, s.p.stats().cold, s.p.stats().in_place), (1, 2, 12));
    }

    /// E-9 (fork vs in place): the slot a new conversation would evict anyway is reused in place
    /// even when little is shared — copying its prefix out would evict a newer conversation.
    #[test]
    fn the_least_recently_used_slot_is_reused_in_place_rather_than_forked() {
        let mut s = Sim::new(2, 64, 8);
        let sys = seq(1, 200);
        let a = cat(&[&sys, &seq(2, 30)]);
        s.turn(&a, &seq(3, 400));
        assert_eq!(s.kinds(0), vec![(192, Turn), (512, Tail), (576, Tail)]);
        let other = seq(4, 300);
        assert_eq!(s.turn(&other, &seq(5, 10)).slot, 1);
        // 200 of slot 0's 629 tokens are shared, far below the threshold; slot 0 is the least
        // recently used, so it is rewound rather than forked into slot 1.
        let c = cat(&[&sys, &seq(6, 50)]);
        let ran = s.turn(&c, &seq(7, 10));
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 192, 200));
        assert_eq!((s.p.stats().forks, s.p.stats().in_place), (0, 1));
        assert_eq!(s.p.history(1).len(), 309, "the newer conversation is untouched");
    }

    /// E-9 (retention): two tails, the turn checkpoints of the last `turn_keep` turns, and an
    /// anchor every `anchor_interval` tokens.
    #[test]
    fn tails_turns_and_anchors_are_retained() {
        let mut s = Sim::new(1, 64, 2).policy(256, 0.5);
        let mut prompt = seq(1, 100);
        let response = seq(2, 500);
        s.turn(&prompt, &response);
        assert_eq!(s.p.history(0).len(), 599);
        assert_eq!(s.kinds(0), vec![(64, Turn), (256, Anchor), (512, Tail), (576, Tail)]);
        // Turn 2 resumes at 576 = floor64(prompt end): it becomes this turn's checkpoint too.
        prompt = cat(&[&prompt, &response, &seq(3, 20)]);
        let response = seq(4, 100);
        assert_eq!(s.turn(&prompt, &response).restored, 576);
        assert_eq!(s.kinds(0), vec![(64, Turn), (256, Anchor), (512, Anchor), (576, Turn), (640, Tail), (704, Tail)]);
        // Turn 3: with `turn_keep` 2, turn 1's checkpoint at 64 goes.
        prompt = cat(&[&prompt, &response, &seq(5, 20)]);
        let response = seq(6, 10);
        assert_eq!(s.turn(&prompt, &response).restored, 704);
        assert_eq!(s.kinds(0), vec![(256, Anchor), (512, Anchor), (576, Turn), (640, Tail), (704, Tail)]);
        // Turn 4: turn 2's checkpoint at 576 goes; anchors stay, and the 770-token prompt moved
        // the tails on.
        prompt = cat(&[&prompt, &response, &seq(7, 20)]);
        assert_eq!(s.turn(&prompt, &seq(8, 10)).restored, 704);
        assert_eq!(s.kinds(0), vec![(256, Anchor), (512, Anchor), (704, Tail), (768, Tail)]);
        // A deep rewind resumes from an anchor instead of from 0.
        let rewound = cat(&[&prompt[..300], &seq(9, 10)]);
        let ran = s.turn(&rewound, &seq(10, 3));
        assert_eq!((ran.restored, ran.shared), (256, 300));
    }

    /// E-9 (eviction order): a full budget gives up the least recently used slot's turn
    /// checkpoints, oldest first, then its anchors, the coarsest spacing last; then the requesting
    /// slot's own; tails never. (These prompts end before the first checkpoint: there is none before their
    /// end.)
    #[test]
    fn eviction_takes_turns_then_anchors_and_never_a_tail() {
        let mut b = ReferenceBackend::new();
        let cfg = PoolConfig { slots: 3, capacity_tokens: 1024, checkpoint_budget: 9 * RB, turn_keep: 8 };
        let mut p = HostStatePool::new(geom(), cfg, &mut b).unwrap().with_policy(128, 0.5);
        let kinds = |p: &HostStatePool, slot: SlotId| p.checkpoints(slot).iter().map(|c| (c.0, c.1)).collect::<Vec<_>>();
        let mut a = p.acquire(&[1; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        let sa = a.slot;
        for (at, kind) in [(64, Turn), (128, Tail), (192, Turn), (192, Tail), (256, Tail), (320, Tail), (384, Tail), (448, Tail)] {
            reach(&mut p, &mut a, &[1; 1024], at, kind, &mut b);
        }
        assert_eq!(kinds(&p, sa), vec![(64, Turn), (128, Anchor), (192, Turn), (256, Anchor), (384, Tail), (448, Tail)]);
        p.release(a, Outcome::Ok);
        let mut c = p.acquire(&[2; 10], CachePolicy::UseAndStore, &mut b).unwrap();
        let sc = c.slot;
        for (at, kind) in [(64, Tail), (64, Turn), (128, Tail), (192, Tail)] {
            reach(&mut p, &mut c, &[2; 1024], at, kind, &mut b);
        }
        assert_eq!(kinds(&p, sc), vec![(64, Turn), (128, Tail), (192, Tail)]);
        assert_eq!((p.stats().checkpoints, p.stats().checkpoint_capacity), (9, 9));
        let left = |p: &HostStatePool, slot: SlotId| p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
        let mut grow = |p: &mut HostStatePool, at: Position| reach(p, &mut c, &[2; 1024], at, Tail, &mut b);
        // The other slot's turn checkpoints, oldest first …
        grow(&mut p, 256);
        assert_eq!(left(&p, sa), vec![128, 192, 256, 384, 448]);
        grow(&mut p, 320); // a tail rolling forward reuses its own record
        assert_eq!(left(&p, sa), vec![128, 192, 256, 384, 448]);
        grow(&mut p, 384);
        assert_eq!(left(&p, sa), vec![128, 256, 384, 448]);
        // … then its anchors: 128 lies on the finest grid, 256 on a coarser one.
        grow(&mut p, 448);
        grow(&mut p, 512);
        assert_eq!(left(&p, sa), vec![256, 384, 448]);
        grow(&mut p, 576);
        grow(&mut p, 640);
        assert_eq!(left(&p, sa), vec![384, 448], "only the tails are left");
        assert_eq!(left(&p, sc), vec![64, 128, 256, 384, 512, 576, 640]);
        // Nothing of the other slot may go now: the requesting slot's own turn checkpoint, then
        // its own anchors from the finest grid.
        grow(&mut p, 704);
        grow(&mut p, 768);
        assert_eq!(left(&p, sc), vec![128, 256, 384, 512, 640, 704, 768]);
        grow(&mut p, 832);
        grow(&mut p, 896);
        assert_eq!(left(&p, sc), vec![256, 384, 512, 640, 768, 832, 896]);
        grow(&mut p, 960);
        grow(&mut p, 1024);
        assert_eq!(left(&p, sc), vec![256, 512, 640, 768, 896, 960, 1024]);
        assert_eq!(left(&p, sa), vec![384, 448]);
        let st = p.stats();
        assert_eq!((st.checkpoints, st.checkpoints_evicted, st.checkpoints_dropped, st.slots_evicted), (9, 7, 0, 0));
    }

    /// E-9 (eviction order): of what the conversation can spare the anchors go first and then the branch checkpoints. After
    /// that goes what it goes on from, and last of all the deepest checkpoint before the end of the prompt.
    #[test]
    fn eviction_takes_branch_checkpoints_after_anchors_and_the_last_one_before_the_prompt_s_end_at_the_end() {
        let mut s = Sim::new(2, 10, 8).policy(128, 0.5);
        let a = seq(1, 700);
        s.turn(&a, &seq(2, 10));
        // So that slot 0 is the one to reuse.
        assert_eq!(s.turn(&seq(3, 30), &seq(4, 5)).slot, 1);
        let ran = s.turn(&cat(&[&a[..460], &seq(5, 300)]), &seq(6, 140));
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 384, 460));
        let mut want: Vec<(Position, CheckpointKind)> = [128, 256, 384, 512, 640, 768].map(|at| (at, Anchor)).to_vec();
        want.extend([(448, Turn), (704, Turn), (832, Tail), (896, Tail)]);
        want.sort_by_key(|c| c.0);
        assert_eq!((s.kinds(0), s.branch_checkpoints(0)), (want, vec![448]));
        assert_eq!((s.p.stats().checkpoints, s.p.stats().checkpoints_evicted), (10, 0));
        // One record after the other for the other slot, which has nothing to spare itself.
        let mut gone = vec![];
        for at in (64..=512).step_by(64) {
            let had = s.at(0);
            let free = s.p.free_record(1, TURN).unwrap();
            s.p.records[free].owner = Some(Owner { slot: 1, at, roles: TAIL, turn: 0 });
            gone.extend(had.into_iter().filter(|p| !s.at(0).contains(p)));
        }
        // 1, 3, 2 and 4 times 128, and where the prompts part; the prompt's end, the anchor in the answer, 5 times 128.
        assert_eq!(gone, vec![128, 384, 256, 512, 448, 704, 768, 640]);
        // Tails are left where they are.
        assert_eq!((s.p.free_record(1, TURN), s.kinds(0), s.p.stats().checkpoints_evicted), (None, vec![(832, Tail), (896, Tail)], 8));
    }

    /// The engine keeps the state before a prompt's last token too, off the grid. That is no help to a
    /// prompt that parts from this one before, and goes before the checkpoint that is.
    #[test]
    fn the_end_of_a_prompt_does_not_take_the_place_of_the_last_checkpoint_before_it() {
        let mut b = ReferenceBackend::new();
        let cfg = PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: 5 * RB, turn_keep: 8 };
        let mut p = HostStatePool::new(geom(), cfg, &mut b).unwrap().with_policy(128, 0.5);
        let (prompt, other) = (seq(1, 470), seq(2, 500));
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        for (at, kind) in [(128, Anchor), (256, Anchor), (384, Tail), (448, Tail), (469, Turn)] {
            reach(&mut p, &mut lease, &prompt, at, kind, &mut b);
        }
        let slot = lease.slot;
        p.release(lease, Outcome::Ok);
        let at = |p: &HostStatePool| p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
        assert_eq!(at(&p), vec![128, 256, 384, 448, 469]);
        let mut lease = p.acquire(&other, CachePolicy::UseAndStore, &mut b).unwrap();
        for (more, left) in [(64, vec![256, 384, 448, 469]), (192, vec![256, 384, 448])] {
            reach(&mut p, &mut lease, &other, more, Turn, &mut b);
            assert_eq!(at(&p), left);
        }
        p.release(lease, Outcome::Ok);
        let sibling = cat(&[&prompt[..300], &seq(3, 50)]);
        assert_eq!(p.acquire(&sibling, CachePolicy::UseAndStore, &mut b).unwrap().restored_to, 256);
    }

    /// Two prompts that part shortly before the end of the first: the second resumes from the last
    /// anchor before that end, however many of the others another conversation has taken by then, and
    /// however long the answer was. That one takes none of the later ones either: it has anchors of its own to spare.
    #[test]
    fn sibling_divergence_retains_last_pre_tail_anchor_under_budget_pressure() {
        let a = seq(10, 131_008);
        let anchors: Vec<Position> = (1..32).map(|i| i * 4_096).collect();
        // An answer of a thousand tokens takes the tails along and leaves two turn checkpoints at the end of
        // the prompt, and an anchor after it.
        for (answer, ends, theirs, taken) in [(10, &[130_944, 131_008][..], 34, 30), (1_000, &[130_944, 131_008, 131_072, 131_904, 131_968], 31, 32)] {
            // Room for the whole of one long conversation, and for three checkpoints of another.
            let mut s = Sim::long(2, 34 + 3);
            s.turn(&a, &seq(20, answer));
            assert_eq!(s.at(0), [&anchors[..], ends].concat());
            let other = s.turn(&seq(30, 131_968), &seq(40, 10));
            assert_eq!((other.slot, s.at(1).len(), s.p.stats().checkpoints_evicted), (1, theirs, taken));
            assert_eq!(s.at(0), [&[126_976], ends].concat());
            // Of the 130,816 tokens they share, 3,840 are read again.
            let ran = s.turn(&cat(&[&a[..130_816], &seq(50, 100)]), &seq(60, 10));
            assert_eq!((ran.slot, ran.restored, ran.shared), (0, 126_976, 130_816), "after an answer of {answer}");
            assert_eq!(s.branch_checkpoints(0), vec![130_816]);
        }
    }

    /// Where two prompts have parted, the next one that begins like them resumes, though another
    /// conversation has taken every anchor of the slot in the meantime.
    #[test]
    fn sibling_branch_checkpoint_survives_anchor_eviction() {
        // The two long conversations below, but of the first only what the next turn goes on from.
        let mut s = Sim::long(2, 34 + 3);
        let a = seq(10, 131_968);
        let begins_like_it = |id: u32| cat(&[&a[..131_776], &seq(id, 150)]);
        s.turn(&a, &seq(20, 10));
        // So that slot 0 is the one to reuse.
        assert_eq!(s.turn(&seq(30, 30), &seq(40, 5)).slot, 1);
        // An answer long enough for the tails to leave the end of the prompt, 131,904, behind.
        let ran = s.turn(&begins_like_it(50), &seq(60, 150));
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 131_072, 131_776));
        let ends = [(131_776, Turn), (131_904, Turn), (131_968, Tail), (132_032, Tail)];
        assert_eq!((s.at(0).len(), &s.kinds(0)[32..], s.branch_checkpoints(0)), (36, &ends[..], vec![131_776]));
        // The other slot fills with anchors of its own.
        assert_eq!(s.turn(&seq(70, 131_968), &seq(80, 10)).slot, 1);
        assert_eq!((s.at(1).len(), s.p.stats().checkpoints_evicted, s.kinds(0)), (33, 33, ends.to_vec()));
        let ran = s.turn(&begins_like_it(90), &seq(100, 10));
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 131_776, 131_776));
    }

    /// Without anchors (`--anchor-interval 0`) a branch checkpoint is the only thing a prompt that begins
    /// like the others can resume from. It outlives younger turn checkpoints.
    #[test]
    fn sibling_divergence_with_zero_anchor_interval_keeps_branch() {
        let mut s = Sim::long(2, 6).policy(0, 0.5);
        let a = seq(10, 131_968);
        s.turn(&a, &seq(20, 10));
        assert_eq!(s.kinds(0), vec![(131_904, Tail), (131_968, Tail)]);
        // Nothing to resume from: read from the first token on, and a branch checkpoint is left behind.
        let mut b = cat(&[&a[..131_776], &seq(30, 70)]);
        let ran = s.turn(&b, &seq(40, 10));
        assert_eq!((ran.slot, ran.restored, s.branch_checkpoints(1)), (1, 0, vec![131_776]));
        // Three more turns, each with a turn checkpoint of its own. The last one finds no free record,
        // and in the other slot nothing but tails: it takes 131,840 from its own.
        for turn in 0..3 {
            b = cat(&[&b, &seq(40 + 10 * turn, 10), &seq(100 + 10 * turn, 60)]);
            assert_eq!(s.turn(&b, &seq(50 + 10 * turn, 10)).slot, 1);
        }
        assert_eq!(s.kinds(1), vec![(131_776, Turn), (131_904, Turn), (131_968, Tail), (132_032, Tail)]);
        assert_eq!((s.branch_checkpoints(1), s.p.stats().checkpoints_evicted), (vec![131_776], 1));
        let ran = s.turn(&cat(&[&a[..131_776], &seq(200, 70)]), &seq(210, 10));
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 131_776, 131_776));
    }

    /// The next turn of a conversation continues its history and parts from nothing: what it resumes
    /// from is a plain turn checkpoint, one per turn, and no reason to give up an anchor.
    #[test]
    fn a_branch_checkpoint_is_where_a_prompt_parts_from_a_history_and_not_where_it_continues_one() {
        let mut s = Sim::new(3, 64, 3);
        let mut talk = seq(1, 300);
        for turn in 0..4 {
            s.turn(&talk, &seq(10 + turn, 100));
            assert_eq!(s.branch_checkpoints(0), vec![], "turn {turn}");
            talk = cat(&[&talk, &seq(10 + turn, 100), &seq(20 + turn, 30)]);
        }
        // Its last message is edited, in place.
        let edited = cat(&[&talk[..720], &seq(30, 100)]);
        assert_eq!((s.turn(&talk, &seq(40, 5)).slot, s.turn(&edited, &seq(41, 5)).slot), (0, 0));
        assert_eq!(s.branch_checkpoints(0), vec![704]);
        // A request that begins like one that is running does not know how that one goes on.
        let (running, _) = s.open(&seq(2, 200), CachePolicy::UseAndStore);
        let sibling = s.turn(&cat(&[&seq(2, 200), &seq(50, 100)]), &seq(51, 5));
        assert_eq!((sibling.slot, sibling.restored, s.branch_checkpoints(sibling.slot)), (2, 192, vec![192]));
        assert_eq!(s.branch_checkpoints(running.slot), vec![]);
        // `turn_keep` retires a branch checkpoint like any turn checkpoint.
        let mut talk = cat(&[&edited, &seq(41, 5)]);
        for turn in 0..3 {
            assert_eq!(s.branch_checkpoints(0), vec![704], "turn {turn}");
            talk = cat(&[&talk, &seq(60 + turn, 70)]);
            s.turn(&talk, &seq(70 + turn, 5));
            talk = cat(&[&talk, &seq(70 + turn, 5)]);
        }
        assert!(s.branch_checkpoints(0).is_empty() && !s.at(0).contains(&704), "{:?}", s.kinds(0));
    }

    /// The same where the RAM tier is the one that has the history.
    #[test]
    fn a_prompt_can_part_from_a_history_in_the_ram_tier() {
        let mut s = Sim::new(1, 64, 8).ram_tier(1 << 20);
        let (a, answer) = (seq(1, 500), seq(2, 100));
        s.turn(&a, &answer);
        s.turn(&seq(3, 300), &seq(4, 5));
        // It comes back and goes on.
        let next = cat(&[&a, &answer, &seq(5, 40)]);
        assert_eq!((s.turn(&next, &seq(6, 5)).restored, s.branch_checkpoints(0)), (576, vec![]));
        s.turn(&seq(3, 300), &seq(4, 5));
        // Another one begins like it.
        assert_eq!((s.turn(&cat(&[&a, &seq(7, 40)]), &seq(8, 5)).restored, s.branch_checkpoints(0)), (448, vec![448]));
        assert_eq!(s.p.stats().tier.restores, 3);
    }

    /// Where a prompt parts from a history is a matter of its tokens, whatever rows the RAM tier has of them.
    /// One that drafts computes again what has none of the drafter's, and leaves its branch checkpoint where any
    /// other prompt would.
    #[test]
    fn a_prompt_that_drafts_parts_from_a_history_without_the_drafters_rows() {
        let mut s = Sim::new(1, 64, 8).ram_tier(1 << 20);
        // Where a request resumes, and its branch checkpoints. Another conversation takes the slot after it.
        let mut turn = |drafts: bool, prompt: &[u32], answer: u32| {
            s.drafts = drafts;
            let ran = (s.turn(prompt, &seq(answer, 100)).restored, s.branch_checkpoints(0));
            s.turn(&seq(3, 300), &seq(4, 5));
            ran
        };
        // Nothing to resume from for the second one, and the third one that begins alike has what it left.
        let a = seq(1, 500);
        let begins_like_it = |id: u32| cat(&[&a[..400], &seq(id, 300)]);
        assert_eq!(turn(false, &a, 2), (0, vec![]));
        assert_eq!(turn(true, &begins_like_it(5), 6), (0, vec![384]));
        assert_eq!(turn(true, &begins_like_it(7), 8), (384, vec![384]));
        // The end of the drafter's rows is no such place: this conversation goes on, with drafts, without and with.
        let first = seq(10, 200);
        let second = cat(&[&first, &seq(11, 100), &seq(12, 100)]);
        let third = cat(&[&second, &seq(13, 100), &seq(14, 50)]);
        assert_eq!(turn(true, &first, 11), (0, vec![]));
        assert_eq!(turn(false, &second, 13), (256, vec![]));
        assert_eq!(turn(true, &third, 15), (256, vec![]));
    }

    /// E-9 (eviction order): tails go only with their slot — the tail of an active request evicts
    /// the least recently used idle slot whole; a checkpoint that is not a tail is dropped instead.
    #[test]
    fn a_tail_evicts_an_idle_slot_whole_and_nothing_else_does() {
        let mut b = ReferenceBackend::new();
        let cfg = PoolConfig { slots: 3, capacity_tokens: 1024, checkpoint_budget: 4 * RB, turn_keep: 8 };
        let mut p = HostStatePool::new(geom(), cfg, &mut b).unwrap();
        let mut tails = |p: &mut HostStatePool, id: u32| {
            let mut lease = p.acquire(&seq(id, 10), CachePolicy::UseAndStore, &mut b).unwrap();
            p.ensure_kv(&lease, 200, &mut b).unwrap();
            p.commit(&mut lease, &seq(id, 200), 200);
            for at in [64, 128] {
                p.store_checkpoint(&mut lease, at, CheckpointKind::Tail, 0, &mut b).unwrap();
            }
            lease
        };
        let idle = tails(&mut p, 1);
        let idle_slot = idle.slot;
        p.release(idle, Outcome::Ok);
        let busy = tails(&mut p, 2);
        assert_eq!(p.stats().checkpoints, 4);
        let mut c = p.acquire(&seq(3, 10), CachePolicy::UseAndStore, &mut b).unwrap();
        // A turn checkpoint finds only tails: it is dropped.
        reach(&mut p, &mut c, &seq(3, 200), 64, Turn, &mut b);
        assert_eq!((p.stats().checkpoints_dropped, p.checkpoints(c.slot).len(), p.history(idle_slot).len()), (1, 0, 200));
        // A tail evicts the idle slot — never the busy one.
        reach(&mut p, &mut c, &seq(3, 200), 64, Tail, &mut b);
        assert_eq!(p.checkpoints(c.slot).len(), 1);
        assert!(p.history(idle_slot).is_empty() && p.checkpoints(idle_slot).is_empty());
        assert_eq!(p.checkpoints(busy.slot).len(), 2);
        assert_eq!(p.stats().slots_evicted, 1);
        // With every other slot busy, a new tail replaces the slot's own older one.
        let mut d = p.acquire(&seq(4, 10), CachePolicy::UseAndStore, &mut b).unwrap();
        reach(&mut p, &mut d, &seq(4, 200), 64, Tail, &mut b);
        assert_eq!(p.stats().checkpoints, 4);
        reach(&mut p, &mut d, &seq(4, 200), 128, Tail, &mut b);
        reach(&mut p, &mut c, &seq(3, 200), 128, Tail, &mut b);
        let at = |p: &HostStatePool, slot: SlotId| p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
        assert_eq!((at(&p, c.slot), at(&p, d.slot), at(&p, busy.slot)), (vec![128], vec![128], vec![64, 128]));
        assert_eq!((p.stats().checkpoints, p.stats().checkpoints_dropped), (4, 1));
    }

    /// E-9 (budget): a small budget is never exceeded, every retained checkpoint matches its
    /// history, and the conversation that just ran can always be resumed.
    #[test]
    fn the_budget_bounds_the_checkpoints_and_the_running_conversation_keeps_its_tail() {
        let mut s = Sim::new(3, 6, 4).policy(128, 0.5);
        s.max_rows = 256;
        let mut rng: u64 = 7;
        let mut next = |n: u64| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (rng >> 33) % n
        };
        let sys = seq(1, 150);
        // Five conversations over three slots, all starting with the same system prompt.
        let mut conversations: Vec<Vec<u32>> = (0..5).map(|c| cat(&[&sys, &seq(10 + c, 20 + 30 * c as usize)])).collect();
        for step in 0..60u32 {
            let c = next(5) as usize;
            let prompt = conversations[c].clone();
            let response = seq(1000 + step, 1 + next(200) as usize);
            let ran = s.turn(&prompt, &response);
            let context_len = (prompt.len() + response.len() - 1) as u64;
            assert_eq!(s.p.history(ran.slot).len() as u64, context_len);
            assert!(s.at(ran.slot).contains(&floor64(context_len)), "step {step}: slot {} has {:?} for {context_len} tokens", ran.slot, s.at(ran.slot));
            // The same conversation, immediately: its tail is there.
            let again = cat(&[&prompt, &response, &seq(2000 + step, 1 + next(30) as usize)]);
            let ran2 = s.turn(&again, &seq(3000 + step, 1 + next(40) as usize));
            assert_eq!((ran2.slot, ran2.restored), (ran.slot, floor64(context_len)), "step {step}");
            conversations[c] = if next(4) == 0 { cat(&[&sys, &seq(4000 + step, 40)]) } else { cat(&[&again, &seq(5000 + step, 5)]) };
            if conversations[c].len() > 3000 {
                conversations[c] = cat(&[&sys, &seq(6000 + step, 25)]);
            }
        }
        let st = s.p.stats();
        assert_eq!(st.checkpoint_capacity, 6);
        assert!(st.checkpoints_evicted > 0 && st.slots_evicted > 0, "{st:?}");
    }

    /// A long pass is cut so that every anchor it crosses fits the staging records.
    #[test]
    fn a_pass_never_holds_more_checkpoints_than_staging_records() {
        let mut s = Sim::new(1, 64, 8).policy(128, 0.5);
        s.max_rows = 2048;
        let prompt = seq(1, 1500);
        let ran = s.turn(&prompt, &seq(2, 2));
        assert_eq!(ran.passes, vec![(0, 512), (512, 512), (1024, 476)]);
        let mut want: Vec<(Position, CheckpointKind)> = (1..=10).map(|i| (i * 128, Anchor)).collect();
        want.extend([(1408, Tail), (1472, Tail)]);
        assert_eq!(s.kinds(0), want);
        // Without planning, a pass keeps its end, the turn checkpoints, and the coarsest anchors.
        let lease = s.p.acquire(&seq(3, 1500), CachePolicy::UseAndStore, &mut s.b).unwrap();
        assert_eq!(s.p.wanted_checkpoints(&lease, 0, 1500).positions(0), vec![512, 1024, 1280, 1472]);
    }

    /// The point where a prompt leaves a cached history gets a checkpoint, so that the next
    /// request sharing the prefix does not start cold again.
    #[test]
    fn a_branch_point_is_kept_where_a_prompt_leaves_a_cached_history() {
        let mut s = Sim::new(2, 64, 8);
        let sys = seq(1, 1000);
        s.turn(&cat(&[&sys, &seq(2, 500)]), &seq(3, 10));
        assert_eq!(s.at(0), vec![1408, 1472]);
        // Shares the 1,000-token system prompt, but slot 0 kept nothing inside it.
        let ran = s.turn(&cat(&[&sys, &seq(4, 500)]), &seq(5, 10));
        assert_eq!((ran.slot, ran.restored), (1, 0));
        assert_eq!(s.kinds(1), vec![(960, Turn), (1408, Tail), (1472, Tail)]);
        // From now on the system prompt is cached: here it is taken out of slot 1 into slot 0,
        // the least recently used.
        let ran = s.turn(&cat(&[&sys, &seq(6, 500)]), &seq(7, 10));
        assert_eq!((ran.slot, ran.restored, ran.shared, ran.passes), (0, 960, 1000, vec![(960, 540)]));
        assert_eq!((s.p.stats().forks, s.p.history(1).len()), (1, 1509));
    }

    /// The same where there is one already, a tail of a short conversation: the prompt that resumes from
    /// it keeps its own when the tails have moved on, for the next prompt that begins alike.
    #[test]
    fn a_branch_point_is_kept_where_a_prompt_resumes_from_it() {
        let mut s = Sim::new(2, 64, 8);
        let sys = seq(1, 200);
        let first = cat(&[&sys, &seq(2, 70)]);
        s.turn(&first, &seq(3, 5));
        assert_eq!(s.kinds(0), vec![(192, Tail), (256, Tail)]);
        let ran = s.turn(&cat(&[&sys, &seq(4, 70)]), &seq(5, 300));
        assert_eq!((ran.slot, ran.restored), (1, 192));
        assert_eq!(s.kinds(1), vec![(192, Turn), (256, Turn), (448, Tail), (512, Tail)]);
        s.turn(&cat(&[&first, &seq(3, 5), &seq(6, 300)]), &seq(7, 5));
        assert!(!s.at(0).contains(&192), "{:?}", s.at(0));
        assert_eq!(s.turn(&cat(&[&sys, &seq(8, 70)]), &seq(9, 5)).restored, 192);
    }

    #[test]
    fn use_only_stores_nothing_and_bypass_starts_cold() {
        let mut s = Sim::new(2, 64, 8);
        let prompt = seq(1, 300);
        s.turn(&prompt, &seq(2, 5));
        assert_eq!(s.kinds(0), vec![(192, Tail), (256, Tail)]);
        // Use-only: the cached prefix is restored; the request leaves no checkpoint behind.
        let (lease, ran) = s.open(&prompt, CachePolicy::UseOnly);
        assert_eq!((ran.slot, ran.restored, ran.shared), (0, 256, 300));
        s.close(lease, &prompt, &seq(3, 200), Outcome::Ok);
        assert_eq!((s.p.history(0).len(), s.at(0)), (499, vec![192, 256]));
        // Bypass: cold, in the other slot, nothing stored — and that slot is the next one reused.
        let (lease, ran) = s.open(&prompt, CachePolicy::Bypass);
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 0, 0));
        s.close(lease, &prompt, &seq(4, 100), Outcome::Ok);
        assert!(s.at(1).is_empty());
        assert_eq!(s.turn(&seq(5, 100), &seq(6, 3)).slot, 1);
        assert_eq!(s.at(0), vec![192, 256], "the cached conversation survived both");
    }

    /// A cancelled request leaves its slot resumable at its last commit (I5), during prefill too.
    #[test]
    fn a_cancelled_prefill_leaves_a_resumable_slot() {
        let mut s = Sim::new(1, 64, 8);
        s.max_rows = 100;
        let prompt = seq(1, 450);
        let mut lease = s.p.acquire(&prompt, CachePolicy::UseAndStore, &mut s.b).unwrap();
        // Two of five passes, then the client goes away.
        for (start, len) in [(0u64, 100u32), (100, 100)] {
            let positions = s.p.wanted_checkpoints(&lease, start, len).positions(start);
            for (k, &p) in positions.iter().enumerate() {
                s.b.write(s.p.checkpoint_staging() + k as u64 * RB, &state_of(&prompt[..p as usize])).unwrap();
            }
            s.p.absorb_checkpoints(&mut lease, &positions, &mut s.b).unwrap();
            s.p.ensure_kv(&lease, start + len as u64, &mut s.b).unwrap();
            s.p.commit(&mut lease, &prompt[start as usize..(start + len as u64) as usize], start + len as u64);
        }
        s.p.release(lease, Outcome::Cancelled);
        s.check();
        assert_eq!((s.p.history(0).len(), s.at(0)), (200, vec![128, 192]));
        let ran = s.turn(&prompt, &seq(2, 3));
        assert_eq!((ran.restored, ran.shared, ran.passes), (192, 200, vec![(192, 100), (292, 100), (392, 58)]));
    }

    /// Under a full budget a fork may take over the checkpoint it resumes from, but never evicts
    /// the slot it copies.
    #[test]
    fn a_fork_under_a_full_budget_keeps_its_source() {
        let mut s = Sim::new(2, 4, 8);
        let a = seq(1, 300);
        let first = seq(2, 200);
        s.turn(&a, &first);
        let a2 = cat(&[&a, &first, &seq(3, 10)]);
        s.turn(&a2, &seq(4, 80));
        assert_eq!(s.kinds(0), vec![(256, Turn), (448, Turn), (512, Tail), (576, Tail)]);
        assert_eq!(s.p.stats().checkpoints, 4);
        // 280 of 589 tokens shared: forked into the empty slot, which needs a record for its own
        // checkpoint at 256 — the oldest turn checkpoint of the source, the very one being copied.
        let b = cat(&[&a[..280], &seq(5, 100)]);
        let (lease, ran) = s.open(&b, CachePolicy::UseAndStore);
        assert_eq!((ran.slot, ran.restored, ran.shared), (1, 256, 280));
        assert_eq!(s.p.history(0).len(), 589, "the source keeps its history");
        assert!(s.at(0).contains(&512) && s.at(0).contains(&576), "and its tails: {:?}", s.at(0));
        s.close(lease, &b, &seq(6, 3), Outcome::Ok);
        assert!(s.at(1).contains(&320));
    }

    /// An architecture without recurrent state has no grid: a prefix resumes at any position
    /// (SPEC user story 69), with the same matching rules and no checkpoints.
    #[test]
    fn an_architecture_without_recurrent_state_resumes_at_any_position() {
        let mut b = ReferenceBackend::new();
        let g = StateGeometry { recurrent_bytes: 0, ..geom() };
        let mut p = HostStatePool::new(g, PoolConfig { slots: 2, capacity_tokens: 1024, checkpoint_budget: 1 << 20, turn_keep: 8 }, &mut b).unwrap();
        let prompt = seq(1, 100);
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((lease.restored_to, p.prefill_pass_rows(&lease, 0, 8192), p.wanted_checkpoints(&lease, 0, 100)), (0, 100, GridBitmap(0)));
        p.ensure_kv(&lease, 109, &mut b).unwrap();
        p.commit(&mut lease, &prompt, 100);
        p.commit(&mut lease, &seq(2, 9), 109);
        p.release(lease, Outcome::Ok);
        assert_eq!(p.checkpoint_staging(), 0);
        // A continuation resumes at the end of the history; a repeat one token before its end.
        let next = cat(&[&prompt, &seq(2, 10), &seq(3, 20)]);
        let lease = p.acquire(&next, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((lease.slot, lease.restored_to, lease.shared_prefix), (0, 109, 109));
        p.release(lease, Outcome::Ok);
        let lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        assert_eq!((lease.restored_to, lease.shared_prefix), (99, 100));
        assert_eq!(p.stats().checkpoints, 0);
    }

    /// What a slot gives up for another conversation is resumed from the RAM tier, in any slot.
    #[test]
    fn a_conversation_pushed_out_of_its_slot_resumes_from_the_ram_tier() {
        let mut s = Sim::new(1, 64, 8).ram_tier(1 << 20);
        let (a, answer) = (seq(1, 500), seq(2, 100));
        s.turn(&a, &answer);
        assert_eq!(s.kinds(0), vec![(448, Turn), (512, Tail), (576, Tail)]);
        assert_eq!(s.turn(&seq(3, 300), &seq(4, 5)).restored, 0);
        // The slot's one turn checkpoint and its deepest one; what they share is held once.
        let mut held: Vec<usize> = s.p.ram_tier_prefixes(false).iter().map(Vec::len).collect();
        held.sort();
        assert_eq!((held, s.p.stats().tier.strips), (vec![448, 576], 9));
        // It goes on where it was. `Sim` compares the state it gets with its tokens.
        let next = cat(&[&a, &answer, &seq(5, 40)]);
        let ran = s.turn(&next, &seq(6, 5));
        assert_eq!((ran.slot, ran.restored, ran.shared, ran.passes), (0, 576, 576, vec![(576, 64)]));
        let st = s.p.stats();
        assert_eq!((st.tier.restores, st.tier.restored_tokens, st.restored_tokens), (1, 576, 576));
        assert_eq!((st.cold, st.forks, st.in_place), (2, 0, 0), "a lease from the RAM tier is none of these");
        // While the slot has it, the slot serves it.
        assert_eq!(s.turn(&next, &seq(7, 5)).restored, 576);
        assert_eq!((s.p.stats().tier.restores, s.p.stats().in_place), (1, 1));
        // The other conversation went the same way.
        assert_eq!(s.turn(&cat(&[&seq(3, 300), &seq(4, 5)]), &seq(8, 5)).restored, 256);
    }

    /// How far a prefix has the drafter's KV rows is known wherever it is kept. A request that drafts resumes
    /// within them and makes the rest, any other one resumes anywhere and makes none.
    #[test]
    fn a_request_that_drafts_resumes_within_the_drafters_rows() {
        /// Runs a request; returns its slot, where it resumed, and how far the slot has the drafter's rows then.
        fn turn(s: &mut Sim, drafts: bool, prompt: &[u32], answer: usize) -> (SlotId, Position, Position) {
            s.drafts = drafts;
            let ran = s.turn(prompt, &seq(9, answer + 1));
            (ran.slot, ran.restored, s.p.drafted(ran.slot))
        }
        let (a, other) = (seq(1, 300), seq(2, 100));
        let next = cat(&[&a, &seq(9, 100), &seq(3, 50)]);

        // In a slot: none after a request that makes none, all after one that does.
        let mut s = Sim::new(1, 64, 8);
        assert_eq!([false, true].map(|drafts| turn(&mut s, drafts, &a, 100)), [(0, 0, 0), (0, 0, 400)]);
        // The next turns make none. They resume at the deepest checkpoint, and the first with drafts where the
        // rows end.
        assert_eq!([false, false, true].map(|drafts| turn(&mut s, drafts, &next, 30)), [(0, 384, 384), (0, 448, 384), (0, 384, 480)]);
        // The row of a position is made with the token after it. Here another one follows the 256 they share.
        assert_eq!(turn(&mut s, false, &cat(&[&a[..256], &other]), 5), (0, 256, 255));
        let (lease, _) = s.open(&next, CachePolicy::Bypass);
        s.p.release(lease, Outcome::Ok);
        assert_eq!(s.p.drafted(0), 0, "an empty slot");

        // A fork has them as far as it goes, and its source keeps them.
        let mut s = Sim::new(2, 64, 8);
        let (lease, _) = s.open(&a, CachePolicy::UseAndStore);
        assert_eq!(turn(&mut s, false, &cat(&[&a, &other]), 5), (1, 256, 256));
        assert_eq!(s.p.drafted(lease.slot), 300);

        // In the RAM tier: once a slot has lost the prefix with them, and it takes no more room than before.
        let mut s = Sim::new(1, 64, 8).ram_tier(1 << 20);
        let resumed = [false, true, true, false].map(|drafts| {
            let ran = turn(&mut s, drafts, &a, 5);
            turn(&mut s, drafts, &other, 5);
            (ran.1, ran.2, s.p.stats().tier.strips)
        });
        assert_eq!(resumed, [(0, 0, 4), (0, 305, 5), (256, 305, 5), (256, 255, 5)]);
    }

    /// A page of `/metrics` is written on another thread, while the pool is the engine's.
    #[test]
    fn the_ram_tiers_counters_can_be_read_from_any_thread() {
        let s = Sim::new(1, 64, 8);
        assert!(s.p.ram_tier_monitor().is_none());
        let mut s = s.ram_tier(1 << 20);
        let monitor = s.p.ram_tier_monitor().unwrap();
        let read = || {
            let m = monitor.clone();
            std::thread::spawn(move || m.stats()).join().unwrap()
        };
        assert_eq!(read(), TierStats { budget_bytes: 1 << 20, ..Default::default() });
        s.turn(&seq(1, 500), &seq(2, 100));
        s.turn(&seq(3, 300), &seq(4, 5));
        let first = read();
        assert_eq!((first, first.points, first.restores), (s.p.stats().tier, 2, 0));
        s.turn(&cat(&[&seq(1, 500), &seq(2, 100), &seq(5, 40)]), &seq(6, 5));
        assert_eq!((read(), read().restores), (s.p.stats().tier, 1));
    }

    /// The branch an edit leaves behind can be gone back to, and what both have in common stays where
    /// it is.
    #[test]
    fn a_branch_left_by_an_edit_resumes_from_the_ram_tier() {
        let mut s = Sim::new(2, 64, 8).ram_tier(1 << 20);
        let (start, one, other) = (seq(1, 400), seq(2, 300), seq(3, 300));
        s.turn(&start, &seq(9, 2));
        let branch = |tail: &[u32]| cat(&[&start, tail]);
        assert_eq!(s.turn(&branch(&one), &seq(4, 5)).restored, 384);
        // Edited: back to 384, in the same slot.
        let ran = s.turn(&branch(&other), &seq(5, 5));
        assert_eq!((ran.slot, ran.restored), (0, 384));
        // And back again. Only the 300 tokens that differ come from the RAM tier: the slot has the rest.
        let ran = s.turn(&cat(&[&branch(&one), &seq(6, 30)]), &seq(7, 5));
        assert_eq!((ran.slot, ran.restored, ran.passes), (0, 640, vec![(640, 90)]));
        assert_eq!((s.p.stats().tier.restores, s.p.stats().tier.restored_tokens), (1, 640 - 384));
        assert_eq!((s.p.stats().slots_evicted, s.p.history(1).len()), (0, 0), "no other slot was needed");
    }

    /// One system prompt, more conversations than slots: each finds the whole of what it had, and the
    /// system prompt is held once.
    #[test]
    fn conversations_beyond_the_slots_share_a_system_prompt_in_the_ram_tier() {
        let mut s = Sim::new(2, 64, 8).ram_tier(1 << 20);
        let sys = seq(1, 1000);
        let mut talks: Vec<Vec<u32>> = (0..8).map(|c| cat(&[&sys, &seq(10 + c, 60)])).collect();
        let mut len = [0u64; 8];
        for round in 0..4u32 {
            for c in 0..8 {
                let answer = seq(100 + 10 * round + c as u32, 30);
                let ran = s.turn(&talks[c], &answer);
                // The second one leaves a checkpoint where it parts from the first; from then on it is
                // there for everyone.
                let want = if round > 0 {
                    floor64(len[c])
                } else if c < 2 {
                    0
                } else {
                    960
                };
                assert_eq!(ran.restored, want, "conversation {c}, round {round}");
                len[c] = talks[c].len() as u64 + 29;
                talks[c] = cat(&[&talks[c], &answer, &seq(500 + 10 * round + c as u32, 20)]);
            }
        }
        let st = s.p.stats();
        assert_eq!((st.tier.evicted, st.tier.refused, st.cold), (0, 0, 2));
        // 15 strips of the system prompt, and those of each conversation after it.
        assert!(st.tier.strips < 15 + 8 * 5, "{st:?}");
    }

    /// The states a kernel leaves in the ring that are none, or that are another prefix's by now, are
    /// not stored, whoever asks.
    #[test]
    fn only_whole_states_are_stored() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt = seq(1, 300);
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        let slot = lease.slot;
        p.ensure_kv(&lease, 322, &mut b).unwrap();
        let mut store = |p: &mut HostStatePool, lease: &mut SlotLease, at: Position, kind: CheckpointKind| {
            let before = (p.checkpoints(slot).len(), p.stats().checkpoints_refused);
            p.store_checkpoint(lease, at, kind, 0, &mut b).unwrap();
            let after = (p.checkpoints(slot).len(), p.stats().checkpoints_refused);
            assert_eq!(after.0 + after.1 as usize, before.0 + before.1 as usize + 1, "stored or refused");
            after.0 > before.0
        };
        assert!(!store(&mut p, &mut lease, 64, Tail), "nobody has committed anything");
        p.commit(&mut lease, &prompt[..299], 299);
        // The state prefill leaves is whole wherever it ends, but only that one is there.
        assert!(!store(&mut p, &mut lease, 298, Turn));
        assert!(store(&mut p, &mut lease, 299, Turn));
        // A window of three rows, all accepted: after the second and the third there are factors.
        p.commit(&mut lease, &[7; 3], 302);
        assert!(!store(&mut p, &mut lease, 302, Tail), "a draft row");
        assert!(!store(&mut p, &mut lease, 256, Tail), "on the grid, but the ring has moved on");
        assert!(!store(&mut p, &mut lease, 320, Tail), "not there yet");
        // One that crosses the grid: the kernel stores that state in full, whichever row it is.
        p.commit(&mut lease, &[7; 17], 319);
        p.commit(&mut lease, &[7; 3], 322);
        assert!(store(&mut p, &mut lease, 320, Tail));
        assert!(!store(&mut p, &mut lease, 321, Tail));
        assert_eq!(p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>(), vec![299, 320]);
    }

    /// Prefill checkpoints are stored before their pass is committed. If it never is, they go.
    #[test]
    fn checkpoints_of_a_pass_nobody_committed_are_dropped() {
        let mut b = ReferenceBackend::new();
        let mut p = pool(&mut b, 8);
        let prompt = seq(1, 300);
        let mut lease = p.acquire(&prompt, CachePolicy::UseAndStore, &mut b).unwrap();
        let slot = lease.slot;
        let at = |p: &HostStatePool| p.checkpoints(slot).iter().map(|c| c.0).collect::<Vec<_>>();
        p.absorb_checkpoints(&mut lease, &[64, 128], &mut b).unwrap();
        p.ensure_kv(&lease, 150, &mut b).unwrap();
        p.commit(&mut lease, &prompt[..150], 150);
        // Off the grid, past the prompt, before the pass: no scan writes that.
        p.absorb_checkpoints(&mut lease, &[200, 320, 128], &mut b).unwrap();
        assert_eq!((p.stats().checkpoints_refused, at(&p)), (3, vec![64, 128]));
        p.absorb_checkpoints(&mut lease, &[192, 256], &mut b).unwrap();
        assert_eq!(at(&p), vec![192, 256]);
        p.release(lease, Outcome::Cancelled);
        assert_eq!((p.history(slot).len(), at(&p)), (150, vec![]));
    }

    /// Others copied from its slot while it ran, and what it had computed by then may be wrong too.
    #[test]
    fn what_was_copied_from_a_faulted_request_goes_with_it() {
        let mut s = Sim::new(6, 64, 8);
        let doc = seq(1, 300);
        let with = |id: u32| cat(&[&doc, &seq(id, 50)]);
        let (other, answer) = (seq(8, 300), seq(9, 5));
        s.turn(&other, &answer);
        let (bad, of_bad) = s.open(&with(2), CachePolicy::UseAndStore);
        // One that began with a copy and has ended, one that still runs, and one that copied from that one.
        let (done, of_done) = s.open(&with(3), CachePolicy::UseAndStore);
        let (runs, of_runs) = s.open(&with(4), CachePolicy::UseAndStore);
        let longer = cat(&[&with(4), &seq(5, 100)]);
        let (second, of_second) = s.open(&longer, CachePolicy::UseAndStore);
        assert_eq!([&of_bad, &of_done, &of_runs, &of_second].map(|r| r.restored), [0, 256, 256, 320]);
        s.close(done, &with(3), &seq(10, 5), Outcome::Ok);
        assert_eq!(s.p.history(of_done.slot).len(), 354);

        s.close(bad, &with(2), &seq(11, 40), Outcome::Faulted);
        for slot in [of_bad.slot, of_done.slot] {
            assert!(s.p.history(slot).is_empty() && s.p.checkpoints(slot).is_empty(), "slot {slot}");
        }
        // Who runs keeps its slot. Its own logits will tell what its rows are worth.
        assert_eq!((s.p.history(of_runs.slot), s.p.history(of_second.slot)), (with(4), longer.clone()));
        // But nobody resumes from there, however much of a prompt they have.
        let (fresh, ran) = s.open(&cat(&[&longer, &seq(6, 10)]), CachePolicy::UseAndStore);
        assert_eq!((ran.restored, ran.shared), (0, 0));
        // From the one that has read it all again they do.
        assert_eq!(s.turn(&cat(&[&longer, &seq(7, 10)]), &seq(12, 5)).restored, 448);
        s.close(runs, &with(4), &seq(13, 5), Outcome::Ok);
        s.close(second, &longer, &seq(14, 5), Outcome::Cancelled);
        for slot in [of_runs.slot, of_second.slot] {
            assert!(s.p.history(slot).is_empty() && s.p.checkpoints(slot).is_empty(), "slot {slot}");
        }
        s.close(fresh, &cat(&[&longer, &seq(6, 10)]), &seq(15, 5), Outcome::Ok);
        assert_eq!(s.turn(&longer, &seq(16, 5)).restored, 448);
        assert_eq!(s.turn(&cat(&[&other, &answer, &seq(17, 20)]), &seq(18, 5)).restored, 256, "it had no part in this one");
    }

    /// It is the request that nobody trusts any more: not its slot, and nobody it copied from.
    #[test]
    fn a_fault_takes_nothing_that_its_request_had_no_part_in() {
        let mut s = Sim::new(4, 64, 8).ram_tier(1 << 20);
        let doc = seq(1, 300);
        let with = |id: u32| cat(&[&doc, &seq(id, 50)]);
        let (first, of_first) = s.open(&with(2), CachePolicy::UseAndStore);
        let (copy, of_copy) = s.open(&with(3), CachePolicy::UseAndStore);
        s.close(first, &with(2), &seq(4, 5), Outcome::Ok);
        s.close(copy, &with(3), &seq(5, 5), Outcome::Ok);
        // The next turn in the slot that was copied from. The copy is of what the turn before had computed.
        let next = cat(&[&with(2), &seq(4, 5), &seq(6, 20)]);
        let (bad, ran) = s.open(&next, CachePolicy::UseAndStore);
        assert_eq!((ran.slot, ran.restored), (of_first.slot, 320));
        s.close(bad, &next, &seq(7, 5), Outcome::Faulted);
        assert!(s.p.history(of_first.slot).is_empty());
        assert_eq!(s.p.history(of_copy.slot).len(), 354);
        // One that began with a copy of that copy.
        let (bad, ran) = s.open(&with(8), CachePolicy::UseAndStore);
        assert_eq!((ran.restored, s.p.stats().forks), (256, 2));
        s.close(bad, &with(8), &seq(9, 5), Outcome::Faulted);
        assert!(s.p.history(ran.slot).is_empty());
        assert_eq!(s.p.history(of_copy.slot).len(), 354, "its source had this before");
        // And one that pushed a conversation out into the RAM tier.
        for id in 10..14 {
            s.turn(&seq(id, 300), &seq(20 + id, 5));
        }
        let before = s.p.ram_tier_prefixes(false);
        let (bad, _) = s.open(&seq(14, 300), CachePolicy::UseAndStore);
        let held = s.p.ram_tier_prefixes(false);
        assert!(!before.is_empty() && held.len() > before.len());
        s.close(bad, &seq(14, 300), &seq(15, 5), Outcome::Faulted);
        assert_eq!((s.p.ram_tier_prefixes(false), s.p.stats().tier.evicted), (held, 0));
    }

    /// The RAM tier does not know which of its strips are whose, so it gives up all of them.
    #[test]
    fn a_fault_reaches_through_the_ram_tier() {
        let mut s = Sim::new(3, 64, 8).ram_tier(1 << 20);
        let doc = seq(1, 300);
        let with = |id: u32| cat(&[&doc, &seq(id, 50)]);
        let (bad, _) = s.open(&with(2), CachePolicy::UseAndStore);
        // A copy ends and is pushed out of its slot, goes on out of the RAM tier, and still runs at the fault.
        assert_eq!(s.turn(&with(3), &seq(4, 5)).restored, 256);
        s.turn(&seq(5, 300), &seq(6, 5));
        s.turn(&seq(7, 300), &seq(8, 5));
        let next = cat(&[&with(3), &seq(4, 5), &seq(9, 20)]);
        let (back, ran) = s.open(&next, CachePolicy::UseAndStore);
        assert_eq!((ran.restored, s.p.stats().tier.restores), (320, 1));
        assert!(s.p.stats().tier.points > 0);
        s.close(bad, &with(2), &seq(10, 5), Outcome::Faulted);
        let tier = s.p.stats().tier;
        assert_eq!((tier.points, tier.strips, tier.used_bytes, tier.evicted), (0, 0, 0, tier.saved), "{tier:?}");
        let (fresh, ran) = s.open(&next, CachePolicy::UseAndStore);
        assert_eq!((ran.restored, ran.shared), (0, 0));
        s.close(back, &next, &seq(11, 5), Outcome::Ok);
        s.close(fresh, &next, &seq(11, 5), Outcome::Ok);
        // It goes on as it began: three conversations later this one comes back from there.
        for id in 12..15 {
            s.turn(&seq(id, 300), &seq(20 + id, 5));
        }
        let ran = s.turn(&cat(&[&next, &seq(11, 5), &seq(16, 20)]), &seq(17, 5));
        assert_eq!((ran.restored, s.p.stats().tier.restores), (320, 2));
    }

    /// Strips from a request that made none of the drafter's rows are copied once more from a slot that has them. No
    /// restore point is new then, and yet the RAM tier holds what the slot's request had copied.
    #[test]
    fn a_fault_reaches_strips_that_only_lacked_the_drafters_rows() {
        let mut s = Sim::new(2, 64, 8).ram_tier(1 << 20);
        let (doc, other) = (seq(1, 300), seq(2, 100));
        // Where a request resumes from the tier, without drafts and with them, and the restore points that ever came.
        let tier = |s: &Sim| ([false, true].map(|drafts| s.p.beyond_slots(&doc, 0, drafts)), s.p.stats().tier.saved);
        s.drafts = false;
        s.turn(&doc, &seq(3, 5));
        s.drafts = true;
        // This one reads it all again. Another one copies from it, in the slot of the first.
        let (bad, of_bad) = s.open(&doc, CachePolicy::UseAndStore);
        let of_copy = s.turn(&doc, &seq(4, 5));
        assert_eq!([(of_bad.slot, of_bad.restored), (of_copy.slot, of_copy.restored)], [(1, 0), (0, 256)]);
        assert_eq!(tier(&s), ([Some(256), None], 1));
        s.turn(&other, &seq(5, 5));
        assert_eq!(tier(&s), ([Some(256), Some(256)], 1));
        s.close(bad, &doc, &seq(6, 5), Outcome::Faulted);
        assert_eq!((tier(&s), s.p.stats().tier.strips), (([None, None], 1), 0));
        assert_eq!((s.p.history(0).len(), s.p.history(1).len()), (104, 0), "the other one had no part in it");
        assert_eq!(s.turn(&doc, &seq(7, 5)).restored, 0);
    }

    /// Who still runs at a fault keeps its text in the prefix tree. Of the strips there the RAM tier has none any more,
    /// nor the drafter's rows in them, and so no request is sent to it.
    #[test]
    fn after_a_fault_no_strip_is_said_to_have_the_drafters_rows() {
        let mut b = ReferenceBackend::new();
        // Without GDP states whatever strip has them is a place to resume from.
        let g = StateGeometry { recurrent_bytes: 0, ..geom() };
        let cfg = PoolConfig { slots: 3, capacity_tokens: 1024, checkpoint_budget: 0, turn_keep: 8 };
        let mut p = HostStatePool::new(g, cfg, &mut b).unwrap().with_ram_tier(1 << 20, &mut b).unwrap();
        let with = |id: u32| cat(&[&seq(1, 300), &seq(id, 50)]);
        let mut open = |p: &mut HostStatePool, prompt: &[u32]| {
            let mut lease = p.acquire(prompt, CachePolicy::UseAndStore, &mut b).unwrap();
            let from = lease.restored_to as usize;
            p.ensure_kv(&lease, prompt.len() as Position, &mut b).unwrap();
            p.commit(&mut lease, &prompt[from..], prompt.len() as Position);
            lease
        };
        let bad = open(&mut p, &with(2));
        let runs = open(&mut p, &with(3));
        // A copy that goes the way of the RAM tier.
        let copy = open(&mut p, &with(4));
        assert_eq!([&bad, &runs, &copy].map(|l| l.restored_to), [0, 300, 300]);
        p.release(copy, Outcome::Ok);
        let other = open(&mut p, &seq(5, 100));
        p.release(other, Outcome::Ok);
        let tier = |p: &HostStatePool| [false, true].map(|drafts| p.beyond_slots(&with(6), 0, drafts));
        assert_eq!(tier(&p), [Some(300); 2]);
        p.release(bad, Outcome::Faulted);
        assert_eq!((p.history(runs.slot), tier(&p)), (with(3), [None; 2]));
        assert_eq!(open(&mut p, &with(6)).restored_to, 0);
    }
}

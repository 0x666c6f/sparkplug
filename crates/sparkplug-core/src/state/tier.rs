//! The RAM tier of the prefix cache (ADR-006): what the slots no longer hold.
//!
//! A slot holds one conversation. It gives it up when another one needs the slot, and part of it when
//! a prompt goes back to an earlier point. What is lost then can still be resumed from here: the KV
//! rows and GDP states of its restore points, in an arena with a byte budget of its own. A prefix
//! that several conversations share is held once.
//!
//! **What it holds** is closed under the two rules of the SSD prefix cache (ADR-008): with a strip it
//! holds every strip before it, and every path ends at a restore point. So whatever it holds can be
//! resumed from it alone, and nothing in it is there for nothing.
//!
//! **Memory.** The arena is cut into frames, one KV strip each, and laid out like a slot's. A GDP
//! state lies in frames too: as many as its bytes need, wherever they are free. So one budget serves
//! both, and whatever frames are free can be used. The budget also counts the token ids of the
//! strips, which are host memory.
//!
//! **Eviction** is GreedyDual-Size (Cao and Irani, 1997): what is cheapest to compute again per byte
//! goes first. A restore point is worth the tokens a request would have to compute again without it,
//! per frame its loss would free: the tokens since the restore point before it, over its GDP state and
//! the strips only it needs. To that is added the tier's *inflation* at its last use. The inflation is
//! the worth of the last thing given up, so what nobody asks for is overtaken by what is used, however
//! much it is worth.
//!
//! A request goes on from the end of a conversation far more often than it goes back into it. So a
//! restore point the tier knows only one way on from, to another restore point, counts for
//! [`GOING_BACK`] of its tokens. One with several ways on is a prefix conversations share, and one
//! with none is where a conversation ended: both count in full.
//!
//! A newcomer is held to the same measure: while there is no room, the cheapest goes, and that may be
//! the newcomer. It is then refused, and nothing is given up for it. That ages what is there, too.
//!
//! **Hints** ([`super::retain`]). A restore point has the hint of the request whose slot it came from, and
//! while that lives its standing comes before its worth: what stands lower is given up first, and among
//! what stands alike the order is the one above. Without hints everything stands alike, and once a hint has
//! run out its restore point is worth what GreedyDual-Size says and nothing more. One group of requests
//! holds no more than half of the tier's frames by its hints: when it brings more, those of its restore points
//! lose theirs that have the lowest priority, and of one priority those used longest ago.
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

use crate::arch::StateGeometry;
use crate::backend::{Backend, BufSlice};
use crate::error::{BackendError, StateError};
use crate::ids::{Position, TokenId};

use super::arena::{Arena, Frames, Rows};
use super::loss::Place;
use super::retain::{standing, Kept, Standing, PLAIN};
use super::tree::{common, NodeId, Point, Tree, ROOT, STRIP};

const GRID: Position = STRIP as Position;

/// Bytes of the token ids of one strip.
const TOKEN_BYTES: u64 = 4 * GRID;

/// How often a request goes back into a conversation, against how often it goes on from its end. In
/// simulated chat traffic anything from 1/16 to 1/4 does about as well (ADR-006).
const GOING_BACK: f64 = 1.0 / 8.0;

/// What the RAM tier holds and what it did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    /// 0 without a RAM tier.
    pub budget_bytes: u64,
    /// Of the budget: the frames in use and their token ids.
    pub used_bytes: u64,
    pub strips: u64,
    /// Restore points; on an architecture with GDP state, each has one.
    pub points: u64,
    /// Requests that resumed from the RAM tier.
    pub restores: u64,
    /// Tokens these did not compute again, beyond what a slot would have saved them.
    pub restored_tokens: u64,
    /// Restore points taken over from slots.
    pub saved: u64,
    /// Restore points given up: to make room, or because something a faulted request had computed was among them.
    pub evicted: u64,
    /// Restore points not taken over: there was no room for them but at the cost of more.
    pub refused: u64,
}

impl TierStats {
    /// Writes them to a page of `/metrics`: `sparkplug_ram_tier_*`.
    pub fn render_prometheus(&self, out: &mut String) {
        // Every field by name: one that is added later has to find its place here.
        let &TierStats { budget_bytes, used_bytes, strips, points, restores, restored_tokens, saved, evicted, refused } = self;
        let gauges = [
            ("budget_bytes", "Bytes the RAM tier of the prefix cache may hold.", budget_bytes),
            ("used_bytes", "Bytes the RAM tier holds: KV strips, GDP states and token ids.", used_bytes),
            ("strips", "KV strips of 64 tokens in the RAM tier.", strips),
            ("restore_points", "Prefixes that can resume from the RAM tier.", points),
        ];
        let counters = [
            ("restores_total", "Requests that resumed from the RAM tier.", restores),
            ("restored_tokens_total", "Prompt tokens the RAM tier saved, beyond what a slot would have.", restored_tokens),
            ("saved_total", "Restore points the RAM tier took over from slots.", saved),
            ("evicted_total", "Restore points the RAM tier gave up, to make room or after a fault.", evicted),
            ("refused_total", "Restore points not taken over: the room they need is worth more as it is used.", refused),
        ];
        for (kind, series) in [("gauge", &gauges[..]), ("counter", &counters[..])] {
            for (name, help, value) in series {
                let _ = writeln!(out, "# HELP sparkplug_ram_tier_{name} {help}\n# TYPE sparkplug_ram_tier_{name} {kind}\nsparkplug_ram_tier_{name} {value}");
            }
        }
    }
}

/// What the tier counts, where any thread can read it.
struct Counts {
    budget_bytes: u64,
    /// Bytes of the budget one frame takes.
    frame_bytes: u64,
    /// Frames of one GDP state.
    state_frames: u32,
    strips: AtomicU64,
    points: AtomicU64,
    restores: AtomicU64,
    restored_tokens: AtomicU64,
    saved: AtomicU64,
    evicted: AtomicU64,
    refused: AtomicU64,
}

impl Counts {
    fn stats(&self) -> TierStats {
        let (strips, points) = (self.strips.load(Relaxed), self.points.load(Relaxed));
        TierStats {
            budget_bytes: self.budget_bytes,
            used_bytes: (strips + points * self.state_frames as u64) * self.frame_bytes,
            strips,
            points,
            restores: self.restores.load(Relaxed),
            restored_tokens: self.restored_tokens.load(Relaxed),
            saved: self.saved.load(Relaxed),
            evicted: self.evicted.load(Relaxed),
            refused: self.refused.load(Relaxed),
        }
    }
}

/// Reads the counters of the RAM tier of a running engine, from any thread.
#[derive(Clone)]
pub struct TierMonitor(Arc<Counts>);

impl TierMonitor {
    pub fn stats(&self) -> TierStats {
        self.0.stats()
    }
}

/// Where a prompt can resume from the RAM tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hit {
    pub at: Position,
    /// The restore point; on an architecture without GDP state, the strip `at` falls into.
    pub node: NodeId,
}

pub(super) struct Tier {
    arena: Arena,
    frames: Frames,
    recurrent_bytes: u64,
    /// Frames of one GDP state.
    state_frames: u32,
    inflation: f64,
    /// Counts uses: of two restore points worth the same, the one used longer ago goes first.
    tick: u64,
    counts: Arc<Counts>,
    /// Views made: each is a walk through the whole tier.
    #[cfg(test)]
    views: u64,
}

/// Bytes of the KV rows and indexer keys of one strip, in all layers.
fn strip_bytes(geom: &StateGeometry) -> u64 {
    geom.kv_layers as u64 * GRID * (geom.kv_row_bytes as u64 + geom.index_key_bytes as u64)
}

/// The frames a budget is good for.
fn frames_in(geom: &StateGeometry, budget: u64) -> u32 {
    (budget / (strip_bytes(geom) + TOKEN_BYTES)).min(u32::MAX as u64) as u32
}

impl Tier {
    /// A tier of at most `budget` bytes, allocated here and now. `None` for a budget of 0, and on an
    /// architecture without KV rows, which has nothing to store in strips.
    pub fn new(geom: &StateGeometry, budget: u64, backend: &mut dyn Backend) -> Result<Option<Tier>, StateError> {
        let strip = strip_bytes(geom);
        if budget == 0 || strip == 0 {
            return Ok(None);
        }
        let frame_bytes = strip + TOKEN_BYTES;
        let (frames, state_frames) = (frames_in(geom, budget), geom.recurrent_bytes.div_ceil(strip) as u32);
        if frames < 1 + state_frames {
            let least = (1 + state_frames as u64) * frame_bytes;
            return Err(StateError::Exhausted(format!("a RAM tier of {budget} B cannot hold one restore point ({least} B)")));
        }
        Ok(Some(Tier {
            arena: Arena::fixed(geom, frames as u64 * GRID, backend)?,
            frames: Frames::new(frames),
            recurrent_bytes: geom.recurrent_bytes,
            state_frames,
            inflation: 0.0,
            tick: 0,
            counts: Arc::new(Counts {
                budget_bytes: budget,
                frame_bytes,
                state_frames,
                strips: AtomicU64::new(0),
                points: AtomicU64::new(0),
                restores: AtomicU64::new(0),
                restored_tokens: AtomicU64::new(0),
                saved: AtomicU64::new(0),
                evicted: AtomicU64::new(0),
                refused: AtomicU64::new(0),
            }),
            #[cfg(test)]
            views: 0,
        }))
    }

    /// Whether prefixes resume only where there is a GDP state.
    fn grid(&self) -> bool {
        self.state_frames > 0
    }

    pub fn stats(&self) -> TierStats {
        self.counts.stats()
    }

    pub fn monitor(&self) -> TierMonitor {
        TierMonitor(self.counts.clone())
    }

    /// A request resumed from here, `gain` tokens beyond what a slot would have saved it.
    pub fn resumed(&self, gain: Position) {
        self.counts.restores.fetch_add(1, Relaxed);
        self.counts.restored_tokens.fetch_add(gain, Relaxed);
    }

    // ---- lookup --------------------------------------------------------------------------------

    /// The deepest place at or before `limit` where `prompt` can resume, and how many tokens it
    /// shares with what the tier holds. `path` is the prompt's walk through the tree. For a request that
    /// `drafts`, a strip without the drafter's rows is not there.
    pub fn find(&self, tree: &Tree, path: &[NodeId], prompt: &[TokenId], limit: Position, drafts: bool) -> (Option<Hit>, Position) {
        let there = |n: NodeId| if drafts { tree[n].drafted } else { tree[n].frame.is_some() };
        let held = path.partition_point(|&n| there(n));
        let node = |strips: usize| if strips == 0 { ROOT } else { path[strips - 1] };
        // Where the prompt leaves the last strip it shares whole, it may share part of another.
        let rest = &prompt[held * STRIP..];
        let next = tree[node(held)].children.iter().filter(|&&c| there(c)).map(|&c| (common(&tree[c].tokens, rest), c));
        let (more, partial) = next.max_by_key(|n| n.0).unwrap_or((0, ROOT));
        let shared = (held * STRIP + more) as Position;
        if !self.grid() {
            // Any position resumes.
            let at = shared.min(limit);
            let strips = at.div_ceil(GRID) as usize;
            let hit = Hit { at, node: if strips <= held { node(strips) } else { partial } };
            return (Some(hit).filter(|h| h.at > 0), shared);
        }
        // From the deepest strip up: first the prompts that ended after it and that this one contains,
        // then the restore point at its own end.
        let hit = (0..=held).rev().find_map(|strips| {
            let (n, rest) = (node(strips), &prompt[strips * STRIP..]);
            let short = tree[n].children.iter().filter(|&&c| tree[c].tokens.len() < STRIP && there(c));
            let ended = short.filter(|&&c| tree[c].end <= limit && rest.starts_with(&tree[c].tokens));
            let deepest = ended.copied().max_by_key(|&c| tree[c].end).or(Some(n).filter(|&n| tree[n].point.is_some() && tree[n].end <= limit));
            deepest.map(|node| Hit { at: tree[node].end, node })
        });
        (hit, shared)
    }

    /// Whether something the tier holds begins with the first `shared` tokens of `prompt`, as many as
    /// [`Tier::find`] says it shares for a request that does not draft, and goes on after them.
    pub fn goes_on(&self, tree: &Tree, path: &[NodeId], prompt: &[TokenId], shared: Position) -> bool {
        let (strips, more) = (shared as usize / STRIP, shared as usize % STRIP);
        let node = if strips == 0 { ROOT } else { path[strips - 1] };
        let part = &prompt[strips * STRIP..shared as usize];
        tree[node].children.iter().any(|&c| tree[c].frame.is_some() && tree[c].tokens.len() > more && tree[c].tokens.starts_with(part))
    }

    /// The restore point `tail` after `last`, if the tier has it.
    fn has(&self, tree: &Tree, last: NodeId, tail: &[TokenId]) -> Option<NodeId> {
        if tail.is_empty() {
            // Without GDP states every strip is one.
            return Some(last).filter(|&n| tree[n].point.is_some() || !self.grid() && tree[n].frame.is_some());
        }
        let exact = tree.child(last, tail);
        if self.grid() {
            return exact;
        }
        exact.or_else(|| tree[last].children.iter().copied().find(|&c| tree[c].frame.is_some() && tree[c].tokens.starts_with(tail)))
    }

    /// A request uses a restore point: it is worth its tokens anew.
    fn touch(&mut self, tree: &mut Tree, node: NodeId) {
        self.tick += 1;
        let (base, used) = (self.inflation, self.tick);
        match &mut tree[node].point {
            Some(p) => (p.base, p.used) = (base, used),
            // Without GDP states any strip can be resumed at. From here on, what comes after it is
            // older than it.
            empty => {
                *empty = Some(Point { state: vec![], base, used, kept: None });
                self.counts.points.fetch_add(1, Relaxed);
            }
        }
    }

    /// Copies the KV rows of positions `[from, hit.at)` into a slot's arena, and the GDP state at
    /// `hit.at` to `ring`. Returns how far the drafter's rows are among them.
    pub fn load(
        &mut self,
        tree: &mut Tree,
        hit: Hit,
        from: Position,
        slot: Rows<'_>,
        ring: Option<BufSlice>,
        sink: &mut dyn Backend,
    ) -> Result<Position, BackendError> {
        let mut strips = vec![];
        let (mut n, mut drafted) = (hit.node, hit.at);
        while n != ROOT && tree[n].end > from {
            let start = tree[tree[n].parent].end;
            let frame = tree[n].frame.expect("the tier holds the path to what it holds");
            let (a, b) = (start.max(from), tree[n].end.min(hit.at));
            strips.push((a, frame as Position * GRID + (a - start), b - a));
            if !tree[n].drafted {
                drafted = a;
            }
            n = tree[n].parent;
        }
        for (at, there, positions) in runs(strips.into_iter().rev()) {
            for (first, place, n) in slot.runs(at, positions) {
                slot.arena.copy(place, &self.arena, there + (first - at), n, sink)?;
            }
        }
        if let (Some(ring), Some(point)) = (ring, &tree[hit.node].point) {
            self.state(point, ring, |state, slice| sink.copy(slice, state))?;
        }
        self.touch(tree, hit.node);
        Ok(drafted)
    }

    /// Goes through a GDP state in frames: every contiguous piece, with the part of `whole` it is.
    fn state(&self, point: &Point, whole: BufSlice, mut each: impl FnMut(BufSlice, BufSlice) -> Result<(), BackendError>) -> Result<(), BackendError> {
        let mut done = 0;
        for run in &point.state {
            for layer in &self.arena.layers {
                for (part, w) in layer.iter().zip(self.arena.width) {
                    let bytes = (run.len() as u64 * GRID * w).min(self.recurrent_bytes - done);
                    if bytes > 0 {
                        each(part.slice(run.start as u64 * GRID * w, bytes), BufSlice { dev: whole.dev + done, bytes })?;
                        done += bytes;
                    }
                }
            }
        }
        debug_assert_eq!(done, self.recurrent_bytes);
        Ok(())
    }

    // ---- saving --------------------------------------------------------------------------------

    /// Takes over the restore points a slot is about to lose, each given as its position and GDP state,
    /// in this order. What the tier has of them already is not copied again. `pin` is a restore point
    /// that must stay.
    pub fn save(
        &mut self,
        tree: &mut Tree,
        slot: &Losing,
        lost: &[(Position, Option<BufSlice>)],
        pin: Option<NodeId>,
        sink: &mut dyn Backend,
    ) -> Result<(), BackendError> {
        let ends = lost.iter().filter_map(|l| slot.path[..l.0 as usize / STRIP].last().copied()).collect();
        let mut plan = Plan { ends, pin, view: None, now: slot.now };
        for &(at, state) in lost {
            // Without GDP states, any part of a conversation that starts at its first token is worth
            // having, so one longer than the whole tier is cut.
            let at = if self.grid() { at } else { at.min(self.frames.total() as Position * GRID) };
            self.save_one(tree, slot, at, state, &mut plan, sink)?;
            #[cfg(test)]
            plan.check(tree);
        }
        Ok(())
    }

    fn save_one(
        &mut self,
        tree: &mut Tree,
        slot: &Losing,
        at: Position,
        state: Option<BufSlice>,
        plan: &mut Plan,
        sink: &mut dyn Backend,
    ) -> Result<(), BackendError> {
        let strips = at as usize / STRIP;
        let (path, tail) = (&slot.path[..strips], &slot.history[strips * STRIP..at as usize]);
        let last = path.last().copied().unwrap_or(ROOT);
        self.complete(tree, slot, at, sink)?;
        if let Some(n) = self.has(tree, last, tail) {
            self.touch(tree, n);
            // Of two requests that left it, the one whose hint stands higher has its way.
            let had = tree[n].point.as_ref().and_then(|p| p.kept);
            if standing(slot.kept.as_ref(), plan.now) > standing(had.as_ref(), plan.now) {
                let frames = self.own_frames(tree, n);
                let kept = self.within_share(tree, slot.kept, frames, Some(n), plan);
                if let (Some(p), Some(_)) = (&mut tree[n].point, kept) {
                    p.kept = kept;
                }
            }
            plan.used(tree, n);
            return Ok(());
        }
        let mut way = path.to_vec();
        if !tail.is_empty() {
            way.push(tree.child_or_new(last, tail));
        }
        let node = *way.last().expect("a restore point is not the empty prefix");
        let held = way.partition_point(|&n| tree[n].frame.is_some());
        let new = (way.len() - held) as u32;
        let kept = self.within_share(tree, slot.kept, new as u64 + self.state_frames as u64, None, plan);
        if new as u64 + self.state_frames as u64 > self.frames.total() as u64 || !self.make_room(tree, &way, held, kept, plan) {
            self.counts.refused.fetch_add(1, Relaxed);
            tree.prune(node, None);
            return Ok(());
        }

        // The state first: what an evicted one left fits it exactly, and strips would break that up.
        let point = Point { state: self.frames.take(self.state_frames), base: 0.0, used: 0, kept };
        let kv = self.frames.take(new);
        let copied = self.fill(held, at, &kv, &point, slot.rows, state, sink);
        if copied.is_err() {
            // Nothing in the tree says that these frames hold anything.
            kv.into_iter().chain(point.state).for_each(|run| self.frames.give(run));
            tree.prune(node, None);
            return copied;
        }
        for (&n, frame) in way[held..].iter().zip(kv.into_iter().flatten()) {
            tree[n].frame = Some(frame);
            tree[n].drafted = tree[n].end <= slot.drafted;
        }
        self.counts.strips.fetch_add(new as u64, Relaxed);
        self.counts.points.fetch_add(1, Relaxed);
        self.counts.saved.fetch_add(1, Relaxed);
        tree[node].point = Some(point);
        self.touch(tree, node);
        plan.used(tree, node);
        Ok(())
    }

    /// The frames a restore point has to itself: its GDP state, and the strips back to the restore point
    /// before it.
    fn own_frames(&self, tree: &Tree, node: NodeId) -> u64 {
        let (mut strips, mut at) = (1, tree[node].parent);
        while at != ROOT && tree[at].point.is_none() {
            (strips, at) = (strips + 1, tree[at].parent);
        }
        self.state_frames as u64 + strips
    }

    /// The hint a restore point of `frames` frames comes in with: its slot's, while that lives. Its group holds
    /// no more than half of the tier by its hints: if these frames are more than its share has left, others of its
    /// restore points lose their hints, the lowest priority first and then the one used longest ago. One that is
    /// too large for the share by itself comes in without, and so does one that only higher ones could make room for:
    /// then nobody loses a hint. `renewed` is the restore point itself, if it is there already: its frames count once.
    fn within_share(&self, tree: &mut Tree, kept: Option<Kept>, frames: u64, renewed: Option<NodeId>, plan: &mut Plan) -> Option<Kept> {
        let kept = kept.filter(|kept| kept.lives(plan.now))?;
        if !kept.holds(plan.now) {
            return Some(kept);
        }
        let share = self.frames.total() as u64 / 2;
        if frames > share {
            return None;
        }
        let lives = |n: &NodeId| Some(*n) != renewed && tree[*n].point.as_ref().is_some_and(|p| p.kept.is_some_and(|k| k.key == kept.key && k.holds(plan.now)));
        let place = |n: NodeId| tree[n].point.as_ref().map(|p| (p.kept.map(|k| k.priority), p.used));
        let mut held: Vec<_> = tree.restore_points().filter(lives).map(|n| (place(n), n, self.own_frames(tree, n))).collect();
        held.sort_unstable();
        let higher = held.iter().filter(|h| h.0.is_some_and(|(priority, _)| priority > Some(kept.priority)));
        if higher.map(|h| h.2).sum::<u64>() + frames > share {
            return None;
        }
        let mut sum: u64 = held.iter().map(|h| h.2).sum();
        for (_, n, own) in held {
            if sum + frames <= share {
                break;
            }
            if let Some(p) = &mut tree[n].point {
                p.kept = None;
            }
            plan.used(tree, n);
            sum -= own;
        }
        Some(kept)
    }

    /// The tier may have strips of the slot's first `at` tokens from requests that did not draft. Those the
    /// slot has the drafter's rows of are copied once more.
    fn complete(&mut self, tree: &mut Tree, slot: &Losing, at: Position, sink: &mut dyn Backend) -> Result<(), BackendError> {
        let upto = at.min(slot.drafted) as usize;
        let (path, tail) = (&slot.path[..upto / STRIP], &slot.history[upto / STRIP * STRIP..upto]);
        let way = path.iter().copied().chain(tree.child(path.last().copied().unwrap_or(ROOT), tail));
        // Before a strip that has them, all have them.
        let mut lack: Vec<NodeId> = way.rev().take_while(|&n| !tree[n].drafted).filter(|&n| tree[n].frame.is_some()).collect();
        lack.reverse();
        let strips = lack.iter().filter_map(|&n| Some((tree[tree[n].parent].end, tree[n].frame? as Position * GRID, tree[n].tokens.len() as u64)));
        for (from, there, positions) in runs(strips) {
            self.take(there, slot.rows, from, positions, sink)?;
        }
        lack.into_iter().for_each(|n| tree[n].drafted = true);
        Ok(())
    }

    /// Copies the KV rows of positions `[from, from + positions)` of a slot to the positions from `at` on.
    fn take(&self, at: Position, slot: Rows<'_>, from: Position, positions: u64, sink: &mut dyn Backend) -> Result<(), BackendError> {
        slot.runs(from, positions).into_iter().try_for_each(|(first, place, n)| self.arena.copy(at + (first - from), slot.arena, place, n, sink))
    }

    /// Copies the KV rows of a slot from strip `first` to position `at` into the frames `kv`, and a GDP
    /// state into those of `point`.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        first: usize,
        at: Position,
        kv: &[std::ops::Range<u32>],
        point: &Point,
        slot: Rows<'_>,
        state: Option<BufSlice>,
        sink: &mut dyn Backend,
    ) -> Result<(), BackendError> {
        let mut from = first as Position * GRID;
        for run in kv {
            let positions = (run.len() as Position * GRID).min(at - from);
            self.take(run.start as Position * GRID, slot, from, positions, sink)?;
            from += positions;
        }
        match state {
            Some(state) => self.state(point, state, |piece, slice| sink.copy(piece, slice)),
            None => Ok(()),
        }
    }

    // ---- eviction ------------------------------------------------------------------------------

    /// Makes room for a newcomer, the restore point at the end of `way`, of which the tier holds the
    /// first `held` strips, by giving up what is worth least. If that comes to be the newcomer, the
    /// answer is no, and nothing is given up.
    fn make_room(&mut self, tree: &mut Tree, way: &[NodeId], held: usize, kept: Option<Kept>, plan: &mut Plan) -> bool {
        let mut missing = ((way.len() - held) as u32 + self.state_frames).saturating_sub(self.frames.left());
        if missing == 0 && plan.view.is_none() {
            return true;
        }
        let grows = held.checked_sub(1).map_or(ROOT, |i| way[i]);
        // The last view will do, unless this newcomer grows from the middle of a chain of it.
        let view = plan.view.take().filter(|view| view.entry(grows).is_some()).unwrap_or_else(|| {
            #[cfg(test)]
            (self.views += 1);
            // A joint is a strip of the slot, so most strips are not looked up.
            View::of(tree, plan.pin, plan.now, |n| tree[n].slots > 0 && (n == grows || plan.ends.contains(&n)))
        });
        // What would be left is tried out first.
        let mut trial = view.clone();
        let newcomer = trial.add(tree, &way[held..], grows, &plan.ends, (self.inflation, self.tick + 1), standing(kept.as_ref(), plan.now));
        let mut inflation = self.inflation;
        let mut victims = vec![];
        while missing > 0 {
            let cheapest = trial.cheapest(self);
            let Some(v) = cheapest.as_ref().filter(|v| v.i != newcomer) else {
                self.inflation = cheapest.filter(|v| v.rank >= PLAIN).map_or(self.inflation, |v| self.inflation.max(v.worth));
                plan.view = Some(view);
                return false;
            };
            // A chain of strips without GDP states is shortened by as much as is needed.
            let strips = if self.grid() { v.strips } else { v.strips.min(missing) };
            victims.push((trial.strips[v.i].node, strips, strips < v.strips));
            trial.give_up(tree, v, strips);
            // What a hint sent out ahead of its worth says nothing about what the others are worth.
            if v.rank >= PLAIN {
                inflation = inflation.max(v.worth);
            }
            missing = missing.saturating_sub(self.state_frames + strips);
        }
        plan.view = Some(trial);
        self.inflation = inflation;
        for (node, strips, shortened) in victims {
            self.give_up(tree, node, strips, shortened);
        }
        true
    }

    /// Gives up the restore point `node` and the last `strips` strips that lead to it.
    fn give_up(&mut self, tree: &mut Tree, node: NodeId, strips: u32, shortened: bool) {
        let mut point = tree[node].point.take().expect("a restore point");
        for run in std::mem::take(&mut point.state) {
            self.frames.give(run);
        }
        let mut at = node;
        for _ in 0..strips {
            let up = tree[at].parent;
            let frame = tree[at].frame.take().expect("a strip of the tier");
            tree[at].drafted = false;
            self.frames.give(frame..frame + 1);
            tree.prune(at, Some(Place::Ram));
            at = up;
        }
        self.counts.strips.fetch_sub(strips as u64, Relaxed);
        if shortened {
            // The path ends here now.
            tree[at].point = Some(point);
        } else {
            self.counts.points.fetch_sub(1, Relaxed);
        }
        self.counts.evicted.fetch_add(1, Relaxed);
    }

    /// Gives up all there is.
    pub fn clear(&mut self, tree: &mut Tree) {
        let mut held: Vec<NodeId> = tree.held().collect();
        // The deepest first: a node goes once nothing hangs below it.
        held.sort_unstable_by_key(|&n| std::cmp::Reverse(tree[n].end));
        for n in held {
            if let Some(point) = tree[n].point.take() {
                point.state.into_iter().for_each(|run| self.frames.give(run));
                self.counts.points.fetch_sub(1, Relaxed);
                self.counts.evicted.fetch_add(1, Relaxed);
            }
            let frame = tree[n].frame.take().expect("a strip of the tier");
            tree[n].drafted = false;
            self.frames.give(frame..frame + 1);
            self.counts.strips.fetch_sub(1, Relaxed);
            tree.prune(n, Some(Place::Ram));
        }
    }

    /// Everything the tier holds, read off the tree and not looked up in it.
    #[cfg(test)]
    pub fn contents(&self, tree: &Tree, read: &dyn Fn(BufSlice) -> Vec<u8>) -> Vec<Held> {
        let mut out = vec![];
        for (id, node) in tree.iter() {
            let Some(point) = &node.point else { continue };
            let mut path = vec![];
            let mut n = id;
            while n != ROOT {
                path.push(n);
                n = tree[n].parent;
            }
            path.reverse();
            let rows = |layer: &[crate::backend::Buf; 2], part: usize| -> Vec<u8> {
                let w = self.arena.width[part];
                let strip = |&n: &NodeId| read(layer[part].slice(tree[n].frame.unwrap() as u64 * GRID * w, tree[n].tokens.len() as u64 * w));
                path.iter().flat_map(strip).collect()
            };
            let layers = self.arena.layers.iter().map(|l| [rows(l, 0), rows(l, 1)]).collect();
            let mut state = vec![];
            if self.grid() {
                let whole = BufSlice { dev: 0, bytes: self.recurrent_bytes };
                let gather = |piece: BufSlice, _| {
                    state.extend(read(piece));
                    Ok(())
                };
                self.state(point, whole, gather).unwrap();
            }
            let drafted = path.iter().rfind(|&&n| tree[n].drafted).map_or(0, |&n| tree[n].end);
            out.push(Held { tokens: tree.prefix(id), drafted, layers, state });
        }
        out
    }

    /// Checks the tier from scratch: every frame is free or holds one thing, the counters are right,
    /// and every path ends at a restore point.
    #[cfg(test)]
    pub fn check(&self, tree: &Tree) {
        let mut used: Vec<u32> = self.frames.runs().into_iter().flatten().collect();
        assert_eq!(used.len() as u32, self.frames.left());
        let (mut strips, mut points) = (0, 0);
        for (id, n) in tree.iter() {
            if let Some(frame) = n.frame {
                used.push(frame);
                strips += 1;
                assert!(n.point.is_some() || n.children.iter().any(|&c| tree[c].frame.is_some()), "node {id} leads to no restore point");
            }
            if let Some(p) = &n.point {
                points += 1;
                let frames: u32 = p.state.iter().map(|r| r.len() as u32).sum();
                assert_eq!(frames, self.state_frames, "node {id}: the frames of a GDP state");
                assert!(p.base <= self.inflation && p.used <= self.tick);
                used.extend(p.state.iter().cloned().flatten());
            }
        }
        used.sort_unstable();
        assert_eq!(used, (0..self.frames.total()).collect::<Vec<_>>(), "every frame is free or holds one thing");
        let s = self.stats();
        assert_eq!((s.strips, s.points), (strips, points));
        let frame_bytes = self.counts.frame_bytes;
        assert_eq!(s.used_bytes, (self.frames.total() - self.frames.left()) as u64 * frame_bytes);
        assert!(s.used_bytes <= s.budget_bytes && self.frames.total() as u64 * frame_bytes <= s.budget_bytes, "{s:?}");
        if self.grid() {
            assert_eq!(s.saved, points + s.evicted, "what came in is there or was given up");
        }
    }
}

/// A slot that is about to lose some of what it holds.
pub(super) struct Losing<'a> {
    /// The nodes of its whole strips.
    pub path: &'a [NodeId],
    pub history: &'a [TokenId],
    /// How much of the history has the drafter's KV rows.
    pub drafted: Position,
    pub rows: Rows<'a>,
    /// The hint of the request that last used it, and the time by the pool's clock.
    pub kept: Option<Kept>,
    pub now: std::time::Duration,
}

/// A restore point of the tier, with its bytes as kernels would find them in a slot: per layer the KV
/// rows and the indexer keys, and the GDP state.
#[cfg(test)]
pub(super) struct Held {
    pub tokens: Vec<TokenId>,
    /// How many of them have the drafter's KV rows.
    pub drafted: Position,
    pub layers: Vec<[Vec<u8>; 2]>,
    pub state: Vec<u8>,
}

// ---- what an eviction would leave ----------------------------------------------------------------

/// What the tier holds, for as long as it takes over what one slot loses. Making it takes a walk
/// through every strip of the tier, so it is made when there is no room for the first time, and as a
/// rule only then.
struct Plan {
    /// The whole strips the lost restore points end with or right after.
    ends: Vec<NodeId>,
    pin: Option<NodeId>,
    view: Option<View>,
    /// The time by the pool's clock: hints live or have run out as of now.
    now: std::time::Duration,
}

impl Plan {
    /// A restore point was used, or came in.
    fn used(&mut self, tree: &Tree, node: NodeId) {
        let Some(view) = &mut self.view else { return };
        match (view.entry(node), &tree[node].point) {
            (Some(i), Some(p)) => (view.strips[i].point, view.strips[i].rank) = (Some((p.base, p.used)), standing(p.kept.as_ref(), self.now)),
            // Without GDP states, that may be any strip of a chain.
            _ => self.view = None,
        }
    }

    /// The view is what one made now would be.
    #[cfg(test)]
    fn check(&self, tree: &Tree) {
        let Some(view) = &self.view else { return };
        let joints: Vec<NodeId> = view.strips.iter().filter(|s| !s.gone).map(|s| s.node).collect();
        let list = |v: &View| {
            let of = |s: &Strip| (s.node, s.first, v.strips[s.up].node, s.end, s.strips, s.whole, s.ways, s.on, s.point, s.rank, s.stays);
            let mut l: Vec<_> = v.strips.iter().filter(|s| !s.gone).map(of).collect();
            l.sort_by_key(|s| s.0);
            l
        };
        assert_eq!(list(view), list(&View::of(tree, self.pin, self.now, |n| joints.contains(&n))));
    }
}

/// The tier as evictions would leave it. A chain of strips with no restore point and no other way on
/// before its end is one entry.
#[derive(Clone)]
struct View {
    /// A strip comes after the one it hangs from; the first is the root.
    strips: Vec<Strip>,
}

#[derive(Clone, Copy)]
struct Strip {
    /// The first strip of the chain and the last.
    first: NodeId,
    node: NodeId,
    up: usize,
    end: Position,
    strips: u32,
    /// Whether it is a way on for those that share the prefix before it: a short strip is not, a
    /// prompt ended there.
    whole: bool,
    /// Strips that hang from it: short ones, whole ones.
    ways: [u32; 2],
    /// Of a short strip, how many of the whole ones beside it begin with it: the prompt was gone on
    /// from.
    on: u32,
    point: Option<(f64, u64)>,
    /// Where its restore point stands by its hint, if it has one that lives ([`super::retain`]).
    rank: Standing,
    stays: bool,
    gone: bool,
}

/// What an eviction gives up: a restore point, and as many strips as only it needs.
struct Victim {
    i: usize,
    rank: Standing,
    worth: f64,
    used: u64,
    strips: u32,
}

impl View {
    /// A `joint` is a strip at which a chain ends whatever comes after it, so that a newcomer can hang
    /// from it. So is `pin`: without GDP states it may be any strip.
    fn of(tree: &Tree, pin: Option<NodeId>, now: std::time::Duration, joint: impl Fn(NodeId) -> bool) -> View {
        let held = |n: NodeId| tree[n].children.iter().copied().filter(|&c| tree[c].frame.is_some());
        let root =
            Strip { first: ROOT, node: ROOT, up: 0, end: 0, strips: 0, whole: true, ways: [0; 2], on: 0, point: None, rank: PLAIN, stays: false, gone: false };
        let mut view = View { strips: vec![root] };
        let mut i = 0;
        while i < view.strips.len() {
            let kids = view.strips.len();
            for first in held(view.strips[i].node) {
                let (mut node, mut strips) = (first, 1);
                while tree[node].point.is_none() && pin != Some(node) && !joint(node) {
                    let mut on = held(node);
                    let (Some(only), None) = (on.next(), on.next()) else { break };
                    (node, strips) = (only, strips + 1);
                }
                let point = tree[node].point.as_ref().map(|p| (p.base, p.used));
                let rank = standing(tree[node].point.as_ref().and_then(|p| p.kept.as_ref()), now);
                view.push(tree, kids, Strip { first, node, up: i, strips, point, rank, stays: pin == Some(node), ..root });
            }
            i += 1;
        }
        view
    }

    /// The entry that ends with the strip `node`. There is none if the strip is inside a chain.
    fn entry(&self, node: NodeId) -> Option<usize> {
        self.strips.iter().position(|s| !s.gone && s.node == node)
    }

    /// Adds an entry below `strip.up`, whose entries come no earlier than `kids`.
    fn push(&mut self, tree: &Tree, kids: usize, mut strip: Strip) {
        strip.end = tree[strip.node].end;
        strip.whole = tree[strip.first].tokens.len() == STRIP;
        if !strip.whole {
            strip.on = self.beside(tree, kids, &strip).count() as u32;
        }
        self.strips[strip.up].ways[strip.whole as usize] += 1;
        self.strips.push(strip);
        self.gone_on(tree, kids, self.strips.len() - 1, 1);
    }

    /// The entries beside `strip` of which one goes on from the other: a short strip and the whole ones
    /// that begin with it.
    fn beside<'a>(&'a self, tree: &'a Tree, kids: usize, strip: &'a Strip) -> impl Iterator<Item = usize> + 'a {
        let none = self.strips[strip.up].ways[!strip.whole as usize] == 0;
        let tokens = &tree[strip.first].tokens;
        let of = self.strips.iter().enumerate().skip(if none { self.strips.len() } else { kids });
        let of = of.filter(|(_, s)| s.up == strip.up && !s.gone && s.whole != strip.whole);
        of.filter(move |(_, s)| if strip.whole { tokens.starts_with(&tree[s.first].tokens) } else { tree[s.first].tokens.starts_with(tokens) }).map(|(k, _)| k)
    }

    /// Entry `i` came or goes (`by` 1 or −1): tells the short strips it begins with.
    fn gone_on(&mut self, tree: &Tree, kids: usize, i: usize, by: i32) {
        let strip = self.strips[i];
        if strip.whole {
            for k in self.beside(tree, kids, &strip).collect::<Vec<_>>() {
                self.strips[k].on = self.strips[k].on.wrapping_add_signed(by);
            }
        }
    }

    /// Adds a newcomer: the strips `new` after `grows`, or none, and the restore point it ends with.
    /// Returns its entry.
    fn add(&mut self, tree: &Tree, new: &[NodeId], grows: NodeId, ends: &[NodeId], now: (f64, u64), rank: Standing) -> usize {
        let mut up = self.entry(grows).expect("a joint of the view");
        let mut first = 0;
        for (i, node) in new.iter().enumerate() {
            if i + 1 == new.len() || ends.contains(node) || tree[new[i + 1]].tokens.len() < STRIP {
                let entry = Strip {
                    first: new[first],
                    node: *node,
                    up,
                    strips: (i + 1 - first) as u32,
                    on: 0,
                    point: None,
                    rank: PLAIN,
                    stays: false,
                    ways: [0; 2],
                    ..self.strips[0]
                };
                self.push(tree, 1, entry);
                (up, first) = (self.strips.len() - 1, i + 1);
            }
        }
        (self.strips[up].point, self.strips[up].rank) = (Some(now), rank);
        up
    }

    /// The restore point that stands lowest by its hint, and of those the one worth least; of two worth the
    /// same, the one used longer ago.
    fn cheapest(&self, tier: &Tier) -> Option<Victim> {
        // Whether the only way on from a strip leads to another restore point.
        let mut leads_on = vec![false; self.strips.len()];
        for (i, s) in self.strips.iter().enumerate().skip(1).rev().filter(|s| !s.1.gone) {
            let ways = self.strips[s.up].ways;
            let whole = ways[1] > 0;
            if s.whole == whole && ways[whole as usize] == 1 {
                leads_on[s.up] = s.point.is_some() || leads_on[i];
            }
        }
        let mut above = vec![0; self.strips.len()];
        let mut best: Option<Victim> = None;
        for (i, s) in self.strips.iter().enumerate().skip(1).filter(|s| !s.1.gone) {
            let up = &self.strips[s.up];
            above[i] = if up.point.is_some() { up.end } else { above[s.up] };
            let Some((base, used)) = s.point.filter(|_| !s.stays) else { continue };
            let (mut strips, mut before) = (0, above[i]);
            if s.ways == [0, 0] {
                strips = s.strips;
                let mut at = s.up;
                while at != 0 {
                    let u = &self.strips[at];
                    if u.stays || u.point.is_some() || u.ways[0] + u.ways[1] > 1 {
                        break;
                    }
                    strips += u.strips;
                    at = u.up;
                }
                if !tier.grid() {
                    before = self.strips[at].end;
                }
            }
            let frames = tier.state_frames + strips;
            if frames == 0 {
                continue;
            }
            let back = leads_on[i] || s.on > 0;
            let worth = base + (s.end - before) as f64 * if back { GOING_BACK } else { 1.0 } / frames as f64;
            if best.as_ref().is_none_or(|b| (s.rank, worth, used) < (b.rank, b.worth, b.used)) {
                best = Some(Victim { i, rank: s.rank, worth, used, strips });
            }
        }
        best
    }

    /// Gives up a victim, and of the strips only it needs the last `strips`.
    fn give_up(&mut self, tree: &Tree, v: &Victim, mut strips: u32) {
        let point = self.strips[v.i].point.take();
        let rank = std::mem::replace(&mut self.strips[v.i].rank, PLAIN);
        let shortened = strips < v.strips;
        let mut at = v.i;
        while strips > 0 {
            let s = &mut self.strips[at];
            if strips < s.strips {
                for _ in 0..strips {
                    s.node = tree[s.node].parent;
                }
                (s.end, s.strips) = (tree[s.node].end, s.strips - strips);
                break;
            }
            strips -= s.strips;
            let (up, whole) = (s.up, s.whole);
            self.gone_on(tree, 1, at, -1);
            self.strips[at].gone = true;
            self.strips[up].ways[whole as usize] -= 1;
            at = up;
        }
        if shortened {
            (self.strips[at].point, self.strips[at].rank) = (point, rank);
        }
    }
}

/// Joins strips, each given as `(position, position in the arena, positions)`, that are neighbours in
/// both.
fn runs(strips: impl Iterator<Item = (Position, Position, u64)>) -> Vec<(Position, Position, u64)> {
    let mut out: Vec<(Position, Position, u64)> = vec![];
    for (at, there, n) in strips {
        match out.last_mut() {
            Some(last) if last.0 + last.2 == at && last.1 + last.2 == there => last.2 += n,
            _ => out.push((at, there, n)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::oracle::{mix, Rng};
    use super::*;
    use crate::backend::{Buf, MemClass};
    use crate::reference::ReferenceBackend;

    /// A tier of whole frames: a strip takes one of 512 B, a GDP state as many as asked for.
    struct Rig {
        b: ReferenceBackend,
        tree: Tree,
        tier: Tier,
        slot: Arena,
        state: Option<Buf>,
        /// The hint of the slot that loses, and the time: none and zero unless a test sets them.
        kept: Option<Kept>,
        now: std::time::Duration,
    }

    fn seq(id: u32, n: usize) -> Vec<TokenId> {
        (0..n as u32).map(|i| id * 100_000 + i).collect()
    }

    fn cat(parts: &[&[TokenId]]) -> Vec<TokenId> {
        parts.concat()
    }

    fn geom(state_frames: u64) -> StateGeometry {
        StateGeometry { kv_layers: 1, kv_row_bytes: 8, index_key_bytes: 0, recurrent_bytes: 512 * state_frames, checkpoint_grid: 64, ring_entries: 4 }
    }

    impl Rig {
        fn new(frames: u64, state_frames: u64) -> Rig {
            let (mut b, g) = (ReferenceBackend::new(), geom(state_frames));
            let tier = Tier::new(&g, frames * (512 + TOKEN_BYTES), &mut b).unwrap().unwrap();
            let state = (state_frames > 0).then(|| b.alloc(g.recurrent_bytes, MemClass::State).unwrap());
            Rig { tier, tree: Tree::new(2), slot: Arena::new(&g, 8192, &mut b).unwrap(), state, b, kept: None, now: std::time::Duration::ZERO }
        }

        /// A slot loses a conversation and these restore points of it, in this order.
        fn lose(&mut self, tokens: &[TokenId], points: &[Position]) {
            self.lose_beside(tokens, points, None);
        }

        /// The same while a restore point is pinned.
        fn lose_beside(&mut self, tokens: &[TokenId], points: &[Position], pin: Option<NodeId>) {
            self.tree.sync(0, tokens);
            let path = self.tree.path(0).to_vec();
            let lost: Vec<_> = points.iter().map(|&at| (at, self.state.map(|s| s.all()))).collect();
            let slot = Losing { path: &path, history: tokens, drafted: tokens.len() as Position, rows: Rows::flat(&self.slot), kept: self.kept, now: self.now };
            self.tier.save(&mut self.tree, &slot, &lost, pin, &mut self.b).unwrap();
            self.tree.cut(0, 0, &[]);
            self.tier.check(&self.tree);
        }

        /// Where a prompt resumes.
        fn find(&self, prompt: &[TokenId]) -> Position {
            self.tier.find(&self.tree, &self.tree.walk(prompt), prompt, prompt.len() as Position - 1, true).0.map_or(0, |h| h.at)
        }

        /// The same, and it does.
        fn resume(&mut self, prompt: &[TokenId]) -> Position {
            let hit = self.tier.find(&self.tree, &self.tree.walk(prompt), prompt, prompt.len() as Position - 1, true).0;
            let Some(hit) = hit else { return 0 };
            self.tier.load(&mut self.tree, hit, 0, Rows::flat(&self.slot), self.state.map(|s| s.all()), &mut self.b).unwrap();
            hit.at
        }

        /// Where a conversation could be resumed if it went on.
        fn end(&self, tokens: &[TokenId]) -> Position {
            self.find(&cat(&[tokens, &[7]]))
        }

        fn counts(&self) -> (u64, u64, u64, u64, u64) {
            let s = self.tier.stats();
            (s.strips, s.points, s.saved, s.evicted, s.refused)
        }
    }

    /// The figures of the ADR: what a budget holds of the model this is for.
    #[test]
    fn one_gib_holds_the_kv_rows_of_180_608_tokens() {
        let nano = StateGeometry { kv_layers: 9, kv_row_bytes: 528, index_key_bytes: 132, recurrent_bytes: 28_409_856, checkpoint_grid: 64, ring_entries: 4 };
        assert_eq!(strip_bytes(&nano), 64 * 5_940);
        assert_eq!((frames_in(&nano, 1 << 30), frames_in(&nano, 1 << 30) * 64), (2_822, 180_608));
        assert_eq!(nano.recurrent_bytes.div_ceil(strip_bytes(&nano)), 75, "a GDP state takes the room of 4,800 tokens");
    }

    #[test]
    fn a_budget_is_none_or_enough_for_a_restore_point() {
        let (mut b, g) = (ReferenceBackend::new(), geom(3));
        assert!(Tier::new(&g, 0, &mut b).unwrap().is_none());
        assert!(matches!(Tier::new(&g, 4 * 768 - 1, &mut b), Err(StateError::Exhausted(_))));
        let tier = Tier::new(&g, 4 * 768, &mut b).unwrap().unwrap();
        assert_eq!((tier.frames.total(), tier.stats().used_bytes), (4, 0));
        // An architecture with nothing but GDP state has no strips to hang it from.
        assert!(Tier::new(&StateGeometry { kv_layers: 0, ..g }, 1 << 20, &mut b).unwrap().is_none());
    }

    /// Dashboards and alerts depend on these names.
    #[test]
    fn every_counter_has_its_series() {
        let s = TierStats { budget_bytes: 1, used_bytes: 2, strips: 3, points: 4, restores: 5, restored_tokens: 6, saved: 7, evicted: 8, refused: 9 };
        let mut page = String::new();
        s.render_prometheus(&mut page);
        let gauges = ["budget_bytes 1", "used_bytes 2", "strips 3", "restore_points 4"].map(|s| (s, "gauge"));
        let counters = ["restores_total 5", "restored_tokens_total 6", "saved_total 7", "evicted_total 8", "refused_total 9"].map(|s| (s, "counter"));
        let lines: Vec<&str> = page.lines().collect();
        assert_eq!(lines.len(), 3 * 9);
        for (l, (sample, kind)) in lines.chunks(3).zip(gauges.into_iter().chain(counters)) {
            let name = sample.split(' ').next().unwrap();
            assert!(l[0].starts_with(&format!("# HELP sparkplug_ram_tier_{name} ")) && l[0].ends_with('.'), "{}", l[0]);
            assert_eq!((l[1], l[2]), (&*format!("# TYPE sparkplug_ram_tier_{name} {kind}"), &*format!("sparkplug_ram_tier_{sample}")));
        }
    }

    #[test]
    fn a_shared_prefix_is_held_once() {
        let mut r = Rig::new(64, 2);
        let sys = seq(1, 640);
        let (a, b) = (cat(&[&sys, &seq(2, 100)]), cat(&[&sys, &seq(3, 200)]));
        r.lose(&a, &[704]);
        assert_eq!(r.counts(), (11, 1, 1, 0, 0));
        // Ten of its thirteen strips are there.
        r.lose(&b, &[832]);
        assert_eq!(r.counts(), (14, 2, 2, 0, 0));
        assert_eq!(r.tier.stats().used_bytes, (14 + 2 * 2) * (512 + TOKEN_BYTES));
        assert_eq!((r.end(&a), r.end(&b)), (704, 832));
        // The prefix itself is no restore point until some slot had one there; it takes no strip.
        let c = cat(&[&sys, &seq(4, 50)]);
        assert_eq!(r.end(&c), 0);
        r.lose(&c, &[640]);
        assert_eq!((r.counts(), r.end(&c)), ((14, 3, 3, 0, 0), 640));
        // The same restore points again: nothing is copied, nothing is counted.
        r.lose(&a, &[704]);
        assert_eq!(r.counts(), (14, 3, 3, 0, 0));
    }

    /// A prompt parts from what the tier holds, or continues it: whether anything comes after the
    /// tokens they share.
    #[test]
    fn what_the_tier_holds_goes_on_or_ends_where_a_prompt_leaves_it() {
        let mut r = Rig::new(64, 1);
        let shares = |r: &Rig, prompt: &[TokenId]| {
            let path = r.tree.walk(prompt);
            let shared = r.tier.find(&r.tree, &path, prompt, prompt.len() as Position - 1, true).1;
            (shared, r.tier.goes_on(&r.tree, &path, prompt, shared))
        };
        let (a, more) = (seq(1, 300), seq(2, 100));
        assert_eq!(shares(&r, &a), (0, false), "an empty tier");
        r.lose(&a, &[299, 192]);
        // Past its end; and within it, on the grid, inside a whole strip, inside the last and short one.
        assert_eq!(shares(&r, &cat(&[&a[..299], &more])), (299, false));
        for at in [0, 128, 200, 256, 270] {
            assert_eq!(shares(&r, &cat(&[&a[..at], &more])), (at as Position, true), "at {at}");
        }
        // A prompt that ends inside.
        assert_eq!((shares(&r, &a[..128]), shares(&r, &a[..270])), ((128, true), (270, true)));
        // Another conversation went on from where that prompt ended, by a strip.
        r.lose(&cat(&[&a, &seq(3, 100)]), &[320]);
        assert_eq!(shares(&r, &cat(&[&a[..299], &more])), (299, true));
        assert_eq!(shares(&r, &cat(&[&a, &seq(3, 100)])), (320, false));
        // What a slot holds is not the tier's.
        r.tree.sync(0, &cat(&[&a, &seq(3, 100)]));
        assert_eq!(shares(&r, &cat(&[&a, &seq(3, 100)])), (320, false));
    }

    /// A prompt that ended off the grid is found by whoever repeats it or goes on from it, and by
    /// nobody else.
    #[test]
    fn a_prompt_end_is_found_by_the_prompts_that_contain_it() {
        let mut r = Rig::new(64, 1);
        let a = seq(1, 300);
        r.lose(&a, &[299, 256]);
        assert_eq!(r.find(&a), 299);
        assert_eq!(r.find(&cat(&[&a, &seq(2, 500)])), 299);
        // Without its last token, the state is one token too deep: that token has to be computed.
        assert_eq!(r.find(&a[..299]), 256);
        assert_eq!(r.find(&cat(&[&a[..290], &seq(2, 100)])), 256);
        assert_eq!(r.find(&a[..256]), 0);
        // Two prompts that end in the same strip.
        r.lose(&a, &[270]);
        assert_eq!((r.find(&a[..299]), r.find(&a), r.counts().0), (270, 299, 6));
    }

    /// What is cheapest to compute again, for the room it takes, goes first.
    #[test]
    fn the_cheapest_restore_point_per_byte_goes_first() {
        // A state takes four frames. 16 strips and a state: 1,024 tokens for 20 frames, 51 each.
        let mut r = Rig::new(20 + 6 + 12, 4);
        let (long, short, middle) = (seq(1, 1024), seq(2, 128), seq(3, 512));
        r.lose(&long, &[1024]);
        // 128 tokens for 6 frames, 21 each; 512 for 12, 43 each. Now the tier is full.
        r.lose(&short, &[128]);
        r.lose(&middle, &[512]);
        assert_eq!((r.counts(), r.tier.frames.left()), ((26, 3, 3, 0, 0), 0));
        // 192 tokens for 7 frames, 27 each. The short one makes room, and the next in line is the
        // newcomer itself: it is one frame short, so it stays out, and so everything stays.
        r.lose(&seq(4, 192), &[192]);
        assert_eq!((r.counts(), r.end(&short)), ((26, 3, 3, 0, 1), 128));
        // 128 tokens again, and the short one was not used since.
        r.lose(&seq(5, 128), &[128]);
        assert_eq!((r.end(&short), r.end(&seq(5, 128)), r.end(&middle), r.end(&long)), (0, 128, 512, 1024));
        // A conversation worth more than the middle one, and that needs the room of both.
        let big = seq(6, 14 * 64);
        r.lose(&big, &[14 * 64]);
        assert_eq!((r.end(&seq(5, 128)), r.end(&middle), r.end(&big), r.end(&long)), (0, 0, 896, 1024));
        assert_eq!(r.counts(), (30, 2, 5, 3, 1));
    }

    /// A conversation loses the points on the way before the one it goes on from.
    #[test]
    fn the_end_of_a_conversation_outlives_the_way_there() {
        let mut r = Rig::new(8 + 3 * 4 + 1, 4);
        let a = seq(1, 512);
        // The end stands for 64 tokens, those on the way for 256 and 192: worth more by their tokens
        // alone, but hardly anybody goes back. 13 a frame against 8 and 6.
        r.lose(&a, &[512, 256, 448]);
        assert_eq!((r.counts(), r.tier.frames.left()), ((8, 3, 3, 0, 0), 1));
        r.lose(&seq(2, 64), &[64]);
        assert_eq!((r.end(&a), r.end(&a[..460]), r.end(&a[..300]), r.end(&seq(2, 64))), (512, 256, 256, 64));
        // The end stands for 256 tokens now, and the other one on the way still for an eighth of as many.
        r.lose(&seq(3, 256), &[256]);
        assert_eq!((r.end(&a), r.end(&a[..300]), r.end(&seq(2, 64)), r.end(&seq(3, 256))), (512, 0, 0, 256));
    }

    /// Where conversations part, the prefix they share counts in full, and it outlives each of them.
    #[test]
    fn a_prefix_many_share_outlives_the_conversations_it_starts() {
        let mut r = Rig::new(40, 4);
        let sys = seq(1, 512);
        r.lose(&cat(&[&sys, &seq(2, 64)]), &[576, 512]);
        for i in 3..40 {
            // Each resumes from the system prompt and is pushed out in turn.
            let c = cat(&[&sys, &seq(i, 128)]);
            assert_eq!(r.resume(&c), 512, "conversation {i}");
            r.lose(&c, &[640]);
            assert_eq!(r.end(&c), 640);
        }
        assert!(r.counts().3 > 30);
    }

    /// However much something is worth, it goes when nobody has asked for it long enough.
    #[test]
    fn what_nobody_asks_for_is_overtaken_by_what_is_used() {
        let mut r = Rig::new(16 + 2 + 3 * 6, 2);
        let old = seq(1, 1024);
        r.lose(&old, &[1024]);
        let mut rounds = 0;
        while r.end(&old) > 0 {
            let c = seq(10 + rounds, 256);
            r.lose(&c, &[256]);
            r.resume(&cat(&[&c, &[7]]));
            rounds += 1;
            assert!(rounds < 100, "it never goes");
        }
        assert!(rounds > 3, "it went with the first eviction");
        assert_eq!(r.end(&seq(9 + rounds, 256)), 256);
    }

    /// A restore point that is about to be loaded is not given up for what its slot loses.
    #[test]
    fn a_pinned_restore_point_stays() {
        let mut r = Rig::new(1 + 4, 4);
        let (a, b) = (seq(1, 64), seq(2, 64));
        r.lose(&a, &[64]);
        let pin = r.tree.walk(&a)[0];
        for (pin, end) in [(Some(pin), 64), (None, 0)] {
            // It has been used longer ago than the newcomer, and is worth no more.
            r.lose_beside(&b, &[64], pin);
            assert_eq!((r.end(&a), r.end(&b)), (end, 64 - end));
        }
    }

    /// The deepest restore point a slot loses goes first, and may be larger than the whole tier. The
    /// others are then planned without it, and the next ones grow from another strip than the first.
    #[test]
    fn a_conversation_longer_than_the_tier_loses_its_end_and_no_more() {
        let mut r = Rig::new(4 + 1 + 1, 1);
        let start = seq(1, 64);
        let (there, a) = (cat(&[&start, &seq(2, 192)]), cat(&[&start, &seq(3, 768)]));
        r.lose(&there, &[256]);
        // The prompt that ended after 25 tokens is worth nothing once it was gone on from. The one of
        // 256 is worth what is there, which was used longer ago.
        r.lose(&a, &[832, 25, 256]);
        assert_eq!((r.end(&a), r.end(&there), r.counts()), (256, 0, (4, 1, 2, 1, 2)));
    }

    /// A request that pushes a conversation out of its slot waits for the plan. However many restore
    /// points go, the tier is walked through once for all of them.
    #[test]
    fn one_view_serves_all_a_slot_loses() {
        let mut r = Rig::new(40, 1);
        r.lose(&cat(&[&seq(1, 320), &seq(2, 1600)]), &[1920]);
        assert_eq!((r.counts().0, r.tier.views), (30, 0));
        // Eight turns, the deepest first. Each hangs from another strip, and the early ones are not
        // gone on from the grid.
        let a = cat(&[&seq(1, 320), &seq(3, 800)]);
        r.lose(&a, &[1088, 130, 256, 299, 384, 640, 700, 960, 1023]);
        assert_eq!((r.end(&a), r.tier.views), (1088, 1));
        assert!(r.counts().2 > 5, "{:?}", r.counts());
    }

    /// The policy as the head of this file words it: a list of restore points, compared token by token,
    /// and nothing remembered of one choice for the next.
    struct Naive {
        /// Tokens, inflation at the last use, tick of the last use.
        points: Vec<(Vec<TokenId>, f64, u64)>,
        inflation: f64,
        tick: u64,
        frames: usize,
        state_frames: usize,
    }

    /// Whole strips two prefixes have in common.
    fn shared(a: &[TokenId], b: &[TokenId]) -> usize {
        a.chunks_exact(STRIP).zip(b.chunks_exact(STRIP)).take_while(|(x, y)| x == y).count()
    }

    impl Naive {
        /// The strips that `p` needs and none of `others` does. Nobody else needs a strip that is not
        /// whole.
        fn only<'a>(p: &[TokenId], others: impl Iterator<Item = &'a (Vec<TokenId>, f64, u64)>) -> usize {
            p.len().div_ceil(STRIP) - others.map(|q| shared(p, &q.0)).max().unwrap_or(0)
        }

        fn used(&self) -> usize {
            let strips: usize = self.points.iter().enumerate().map(|(i, p)| Self::only(&p.0, self.points[..i].iter())).sum();
            strips + self.points.len() * self.state_frames
        }

        /// Whether there is one way on from `p`, and it leads to another restore point.
        fn leads_on(&self, p: &[TokenId]) -> bool {
            let after: Vec<_> = self.points.iter().map(|q| &q.0[..]).filter(|q| q.len() > p.len() && q.starts_with(p)).collect();
            let next = p.len() / STRIP * STRIP + STRIP;
            let mut ways: Vec<_> = after.iter().filter(|q| q.len() >= next).map(|q| &q[..next]).collect();
            ways.sort_unstable();
            ways.dedup();
            if p.len() % STRIP != 0 {
                // A prompt that ended here. It was gone on from if a whole strip begins with it.
                return !ways.is_empty();
            }
            match ways[..] {
                [] => after.len() == 1,
                [way] => self.points.iter().any(|q| q.0 == way) || self.leads_on(way),
                _ => false,
            }
        }

        /// The tokens to compute again without it, per frame its loss would free.
        fn worth(&self, i: usize) -> f64 {
            let (p, base, _) = &self.points[i];
            let before = self.points.iter().map(|q| &q.0).filter(|q| q.len() < p.len() && q.len() % STRIP == 0 && p.starts_with(q));
            let tokens = p.len() - before.map(Vec::len).max().unwrap_or(0);
            let others = self.points.iter().enumerate().filter(|(k, _)| *k != i).map(|(_, q)| q);
            let frames = self.state_frames + Self::only(p, others);
            base + tokens as f64 * if self.leads_on(p) { GOING_BACK } else { 1.0 } / frames as f64
        }

        fn touch(&mut self, p: &[TokenId]) -> bool {
            let Some(q) = self.points.iter_mut().find(|q| q.0 == p) else { return false };
            self.tick += 1;
            (q.1, q.2) = (self.inflation, self.tick);
            true
        }

        fn lose(&mut self, p: &[TokenId], pin: Option<&[TokenId]>) {
            if self.touch(p) || Self::only(p, self.points.iter()) + self.state_frames > self.frames {
                return;
            }
            let (there, mut inflation) = (self.points.clone(), self.inflation);
            self.points.push((p.to_vec(), self.inflation, self.tick + 1));
            while self.used() > self.frames {
                let free = (0..self.points.len()).filter(|&i| Some(&self.points[i].0[..]) != pin);
                let (worth, _, i) = free.map(|i| (self.worth(i), self.points[i].2, i)).min_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
                if self.points[i].0 == p {
                    (self.points, self.inflation) = (there, self.inflation.max(worth));
                    return;
                }
                inflation = inflation.max(worth);
                self.points.remove(i);
            }
            self.inflation = inflation;
            self.touch(p);
        }
    }

    /// Conversations that begin alike lose restore points anywhere, in any order, into tiers of a few
    /// frames up to a few conversations. What stays and what goes is what the policy says, down to the
    /// last bit of what it is worth. (All the while, `Plan::check` compares the view the tier plans on
    /// with a fresh one.)
    #[test]
    fn what_goes_is_what_the_policy_says() {
        let env = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let (first, histories) = (env("SPARKPLUG_TREE_SEED", 0), env("SPARKPLUG_TREE_HISTORIES", 200));
        let (mut evicted, mut refused, mut touched) = (0, 0, 0);
        for seed in first..first + histories {
            let mut rng = Rng(mix(seed));
            let state_frames = 1 + rng.below(4);
            let frames = 1 + state_frames + rng.below(40);
            let mut r = Rig::new(frames, state_frames);
            let mut naive = Naive { points: vec![], inflation: 0.0, tick: 0, frames: frames as usize, state_frames: state_frames as usize };
            let conversation = |rng: &mut Rng| {
                let whole: Vec<TokenId> = (0..rng.below(14)).flat_map(|_| seq(rng.below(2) as u32, STRIP)).collect();
                cat(&[&whole, &seq(rng.below(2) as u32, 1 + rng.below(63) as usize)])
            };
            for step in 0..40 {
                let tokens = conversation(&mut rng);
                let len = tokens.len() as Position;
                if rng.one_in(3) {
                    // A request resumes, and its restore point is worth more than before.
                    let at = r.resume(&tokens) as usize;
                    touched += (at > 0 && naive.touch(&tokens[..at])) as u64;
                }
                if rng.one_in(4) {
                    // Another slot that has some of the same strips.
                    r.tree.cut(1, 0, &[]);
                    r.tree.sync(1, &conversation(&mut rng));
                }
                let mut points: Vec<Position> = (1..=len / GRID).map(|i| i * GRID).filter(|_| rng.one_in(3)).collect();
                points.extend((0..rng.below(4)).map(|_| 1 + rng.below(len)).filter(|at| at % GRID != 0));
                points.sort_unstable();
                points.dedup();
                if rng.one_in(2) {
                    // As the pool hands them over.
                    let deepest = points.pop();
                    points.splice(..0, deepest);
                } else {
                    (1..points.len()).rev().for_each(|i| points.swap(i, rng.below(i as u64 + 1) as usize));
                }
                let there: Vec<NodeId> = r.tree.restore_points().collect();
                let pin = (!there.is_empty() && rng.one_in(3)).then(|| rng.pick(&there));
                let pinned = pin.map(|n| r.tree.prefix(n));
                r.lose_beside(&tokens, &points, pin);
                points.iter().for_each(|&at| naive.lose(&tokens[..at as usize], pinned.as_deref()));

                let of = |n: NodeId| r.tree[n].point.as_ref().map(|p| (r.tree.prefix(n), p.base, p.used)).unwrap();
                let mut got: Vec<_> = r.tree.restore_points().map(of).collect();
                let mut want = naive.points.clone();
                got.sort_unstable_by_key(|p| p.2);
                want.sort_unstable_by_key(|p| p.2);
                assert!(got == want, "seed {seed}, step {step}: {len} tokens lose {points:?}, {} restore points stay, not {}", got.len(), want.len());
                assert_eq!((r.tier.inflation, r.tier.frames.left() as usize), (naive.inflation, naive.frames - naive.used()), "seed {seed}, step {step}");
            }
            let s = r.tier.stats();
            (evicted, refused) = (evicted + s.evicted, refused + s.refused);
        }
        println!("RAM tier against its policy: {histories} histories, {evicted} given up, {refused} refused, {touched} resumed");
        assert!(histories < 100 || evicted > 10 * histories && refused > histories && touched > histories);
    }

    /// After a fault: every frame comes back, and the strips that a slot has too stay in the tree for that slot.
    #[test]
    fn a_cleared_tier_begins_again() {
        for state_frames in [0, 3] {
            let mut r = Rig::new(64, state_frames);
            let sys = seq(1, 640);
            let (a, b, c) = (cat(&[&sys, &seq(2, 100)]), cat(&[&sys, &seq(3, 200)]), seq(4, 70));
            let fill = |r: &mut Rig| {
                // One way with a restore point in the middle and one off the grid, one that parts from it, one apart.
                r.lose(&a, &[704, 299, 640]);
                r.lose(&b, &[832]);
                r.lose(&c, &[69]);
                (r.counts().0, r.counts().1, r.end(&a), r.end(&b), r.find(&c), r.tier.frames.left())
            };
            let full = fill(&mut r);
            assert_eq!((full.2, full.3, full.4), (704, 832, 69));
            let other = cat(&[&sys, &seq(5, 64)]);
            r.tree.sync(1, &other);
            r.tier.clear(&mut r.tree);
            r.tier.check(&r.tree);
            r.tree.check(&[vec![], other]);
            let (strips, points, _, evicted, refused) = r.counts();
            assert_eq!((strips, points, evicted, refused), (0, 0, full.1, 0), "{state_frames} frames a state");
            assert_eq!((r.tier.frames.left(), r.tier.stats().used_bytes), (64, 0));
            assert_eq!((r.end(&a), r.end(&b), r.find(&c)), (0, 0, 0));
            assert_eq!(fill(&mut r), full);
        }
    }

    /// Without GDP states any position resumes, and a conversation is given up from its end.
    #[test]
    fn without_gdp_states_a_conversation_is_shortened() {
        let mut r = Rig::new(10, 0);
        let (a, b) = (seq(1, 500), seq(2, 250));
        r.lose(&a, &[500]);
        assert_eq!((r.counts(), r.end(&a), r.end(&a[..333]), r.find(&a)), ((8, 1, 1, 0, 0), 500, 333, 499));
        // Two frames are free and four are needed: the last two strips of `a` go, no more.
        r.lose(&b, &[250]);
        assert_eq!((r.end(&a), r.end(&b), r.tier.frames.left()), (384, 250, 0));
        // Longer than the whole tier: as much of it as there is room for.
        let mut r = Rig::new(3, 0);
        r.lose(&a, &[500]);
        assert_eq!((r.end(&a), r.counts()), (192, (3, 1, 1, 0, 0)));
    }
}

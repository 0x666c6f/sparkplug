//! From the queue to the first step: admission, the slot and what the cache has of the prompt, and
//! the prefill passes (ARCHITECTURE.md §7.2, §7.3).
//!
//! A request takes its slot when it is admitted, unless its prompt shares a long prefix with one that
//! is still being read: then it waits, and takes the slot when the prefix is there (`prefix`).
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::grow::starved;
use super::pictures::may_encode;
use super::prefill::{pass_rows, Reading};
use super::prefix::{meeting_point, Offer, WORTH_WAITING};
use super::step::{Active, Phase, Runner, Stop, Trace, ROOM};
use super::window::Drafting;
use super::*;
use crate::arch::{PassParts, PassPictures, PrefillPass, PrefillRows, PrefillSegment};
use crate::backend::{SpkSlotView, SpkStepCtl, CTL_IN_DRAFT_CONFIDENCE};
use crate::engine::fifo::Queued;
use crate::error::StateError;
use crate::ids::{Position, TokenId};
use crate::picture::unmarked;
use crate::sampled_drafts::{self, Coupled};
use crate::sampler::{GraphSampler, HostSampler, Sampler};
use crate::state::{CachePolicy, CheckpointKind, MAX_PASS_CHECKPOINTS};
use crate::telemetry::{CacheOutcome, ChunkRecord, LiveCounters, RestoreNote, SpanKind};

/// Names the stop tokens of `req` in its control block, each once and the architecture's EOS first. Returns those the
/// block has no room for, in order.
fn name_stops(ctl: &mut SpkStepCtl, req: &GenerateRequest, eos: TokenId) -> Vec<TokenId> {
    let mut more = vec![];
    let eos = (!req.ignore_eos).then_some(eos);
    for &token in eos.iter().chain(&req.stop_token_ids) {
        let n = ctl.n_stop_ids as usize;
        if ctl.stop_ids[..n].contains(&token) {
            continue;
        }
        match ctl.stop_ids.get_mut(n) {
            Some(room) => (*room, ctl.n_stop_ids) = (token, ctl.n_stop_ids + 1),
            None => more.push(token),
        }
    }
    more.sort_unstable();
    more.dedup();
    more
}

/// A request admitted before another, whose prompt begins as the other's does.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shares {
    with: RequestId,
    /// Where the other can start once this one is read so far ([`meeting_point`]).
    upto: Position,
}

/// What a waiting request knows about the prefix it waits for.
#[derive(Debug, Default)]
pub(super) struct Wait {
    shares: SmallVec<[Shares; 4]>,
    /// It has asked for a slot once, and there were too few free pages.
    short: bool,
    /// It waits for nobody's pages any more, and its time in the queue is on record.
    begun: bool,
    /// Where the request could start now.
    cached: Position,
}

impl Wait {
    /// Whom the request behind `ahead` waits for, and how far that one has to read: the one that
    /// reads the most of its prompt, if that saves it a pass.
    fn reader(&self, ahead: &[Active]) -> Option<(usize, Position)> {
        let worth = self.shares.iter().filter(|s| s.upto >= self.cached + WORTH_WAITING);
        let reader = |s: &Shares| Some((ahead.iter().position(|x| x.q.id == s.with)?, s.upto));
        worth.filter_map(reader).max_by_key(|&(i, upto)| (upto, std::cmp::Reverse(i)))
    }

    /// Forgets the shares that nobody has to wait for any more.
    fn refresh(&mut self, ahead: &[Active]) {
        let Wait { shares, cached, .. } = self;
        shares.retain(|s| {
            // A client that left, and its slot with what it had read.
            let Some(x) = ahead.iter().find(|x| x.q.id == s.with) else { return false };
            let read = x.phase == Phase::Decode || x.read >= s.upto;
            if read {
                *cached = s.upto.max(*cached);
            }
            !read
        });
    }
}

/// A prefill pass that runs in parts, a round for each while anything decodes (`EngineConfig::layered_prefill_rows`).
/// Whoever it reads for stays active until it has ended, even if the client has left: its launches write to the slot.
pub(super) struct CutPass {
    prompts: SmallVec<[PrefillRows; 16]>,
    /// Whose prompts they are, and where the next one that waits for each of them wants a pass to end.
    readers: SmallVec<[(RequestId, Option<Position>); 16]>,
    parts: u32,
    done: u32,
    /// What the parts have taken so far.
    took: Duration,
}

impl CutPass {
    pub(super) fn reads_for(&self, id: RequestId) -> bool {
        self.readers.iter().any(|r| r.0 == id)
    }

    pub(super) fn readers(&self) -> SmallVec<[RequestId; 16]> {
        self.readers.iter().map(|r| r.0).collect()
    }
}

impl Runner {
    /// Admitted: configures the control block and the sampler.
    pub(super) fn admit(&mut self, sh: &Shared, mut q: Queued) -> Active {
        let t_admit = Instant::now();
        self.mark_pictures(&mut q.req);
        // K14 samples what it supports (ARCHITECTURE.md §3.5): greedy, and on a device whose K14
        // draws, temperature > 0 — from the screen's candidates or from the full logits.
        // Everything else is the host sampler's, from the full logits: the same algorithm, the
        // same token.
        let greedy = q.req.sampling.temperature == 0.0;
        let in_graph = GraphSampler.supports(&q.req.sampling, q.req.logprobs) && (greedy || self.stochastic_in_graph);
        let mut ctl = SpkStepCtl { k_drafts: 0, rows: 1, ..Default::default() };
        let sampler: Box<dyn Sampler> = if in_graph {
            GraphSampler.configure(&q.req.sampling, &mut ctl);
            Box::new(GraphSampler)
        } else {
            let mut host = HostSampler::default();
            host.configure(&q.req.sampling, &mut ctl);
            // Restoring the prefix can drop all the picture inputs. The prompt keeps its marks.
            if self.cfg.picture_repetition && !q.req.pictures.is_empty() {
                host.image = self.desk.as_ref().map(|d| d.spec.image);
            }
            if q.req.output_penalties_only {
                host.dictated = q.req.dictated as usize;
            }
            Box::new(host)
        };
        let more_stops = name_stops(&mut ctl, &q.req, self.eos);
        let k_requested = q.req.k.unwrap_or(self.cfg.default_k);
        let fixed_k = q.req.k.is_some() || self.costs.is_none();
        let mtp_k = k_requested.min(self.k_max);
        // Sampled drafts (`sampled_drafts`), for a request whose every step K14 can sample from the screens'
        // candidates and whose windows nobody but the MTP drafter writes. Decided here, once: whether a row is
        // sampled against its draft must not depend on what was drawn.
        let sampled_drafts = match self.cfg.draft_rule {
            DraftRule::Residual { scale } => {
                let may = self.draft_records != 0 && in_graph && !greedy && self.screen && mtp_k > 0 && more_stops.is_empty() && q.req.constraint.is_none();
                Some(q.req.sampling.temperature * scale).filter(|td| may && *td > 0.0 && td.is_finite())
            }
            DraftRule::Greedy => None,
        };
        ctl.draft_temperature = sampled_drafts.unwrap_or(0.0);
        let sampled_drafts = sampled_drafts.is_some();
        // The scores of sampled drafts depend on the drafts drawn before them: the K of such a request goes by how
        // often its drafts were kept, never by what the next ones are.
        if !fixed_k && mtp_k > 0 && !sampled_drafts {
            ctl.flags_in |= CTL_IN_DRAFT_CONFIDENCE;
        }
        // The host writes as many drafts as the engine allows, and the K of a request that names one: at
        // K = 0 it writes none.
        let host_k = self.host_k_max.min(q.req.k.unwrap_or(u8::MAX));
        // A stop token that is not in the block is found behind the step, when what the window holds after it is
        // committed. So nothing comes after it: each step emits one token.
        let (mtp_k, host_k) = if more_stops.is_empty() { (mtp_k, host_k) } else { (0, 0) };
        let room = ROOM.min(q.req.max_new_tokens as usize);
        let mut a = Active {
            sampler,
            screened: in_graph && self.screen,
            speculates: mtp_k > 0,
            drafting: Drafting::new(mtp_k, host_k, q.req.constraint.take()),
            masks: vec![],
            coupled: Coupled::default(),
            stepped: 0,
            lease: None,
            slot: 0,
            view: SpkSlotView::default(),
            ctl,
            more_stops,
            phase: Phase::Waiting,
            wait: Wait::default(),
            read: 0,
            base: 0,
            emitted: Vec::with_capacity(room),
            usage: Usage { prompt_tokens: q.req.prompt.len() as u32, ..Default::default() },
            timings: Timings { queue_wait: t_admit - q.enqueued, ..Default::default() },
            t_admit,
            cramped: false,
            k_requested,
            fixed_k,
            tr: Trace { step_us: Vec::with_capacity(room), itl_us: Vec::with_capacity(room), ..Default::default() },
            q,
        };
        a.state(sh, RequestState::Admitted);
        sh.stat(|s| s.admitted += 1);
        if !self.paged {
            self.begin(sh, &mut a, t_admit);
        }
        a
    }

    /// The wait in the queue is over at `at`, and goes on record. In a pool that the slots share it lasts for as long as there
    /// are no pages for the request, or for one before it. If that comes only after a wait for a prefix that another one
    /// reads, the time goes on record again, whole.
    pub(super) fn begin(&self, sh: &Shared, a: &mut Active, at: Instant) {
        if std::mem::replace(&mut a.wait.begun, true) {
            return;
        }
        (a.t_admit, a.timings.queue_wait) = (at, at - a.q.enqueued);
        sh.tel.span(SpanKind::QueueWait, a.mode(self.lossy), a.q.id.0, 0, a.q.enqueued, a.timings.queue_wait, [a.q.req.prompt.len() as u64, 0, 0, 0]);
    }

    /// Finds the prompts still being read that the last request of `active` shares a prefix with. A
    /// request that caches nothing for others is not waited for, nor, by one that drafts, is one that
    /// leaves no KV rows of the drafter.
    pub(super) fn line_up(&self, active: &mut [Active]) {
        let Some((a, ahead)) = active.split_last_mut() else { return };
        if a.q.req.cache == CachePolicy::Bypass {
            return;
        }
        let reading = ahead.iter().filter(|x| x.phase != Phase::Decode && x.q.req.cache == CachePolicy::UseAndStore);
        let reading = reading.filter(|x| x.speculates || !a.speculates);
        let shares = reading.map(|x| Shares { with: x.q.id, upto: meeting_point(&x.q.req.prompt, &a.q.req.prompt) });
        a.wait.shares = shares.filter(|s| s.upto >= WORTH_WAITING).collect();
        if !a.wait.shares.is_empty() {
            let cached = self.offer(a).best(a.speculates).0;
            a.wait.cached = self.pool.beyond_slots(&a.q.req.prompt, cached, a.speculates).unwrap_or(cached);
        }
    }

    /// What the slots hold of the prompt of `a`.
    fn offer(&self, a: &Active) -> Offer {
        Offer::of(self.pool.as_ref(), &self.next_token, &self.taken, &a.q.req.prompt, a.speculates)
    }

    /// How many tokens of its prompt the pool gets to see: all of them, unless the best its slots have for a
    /// request that drafts ends at the token where another conversation parts from it ([`Offer::best`]) — and
    /// all of them there too if the pool has more of the prompt besides its slots. One row of the drafter is
    /// not worth reading that again.
    fn shown(&self, a: &Active) -> usize {
        let prompt = &a.q.req.prompt;
        if !a.speculates || a.q.req.cache == CachePolicy::Bypass || self.pool.stats().slots_used == 0 {
            return prompt.len();
        }
        let offer = self.offer(a);
        let shown = offer.best(true).1;
        if shown < prompt.len() && self.pool.beyond_slots(prompt, offer.best(false).0, true).is_some() {
            return prompt.len();
        }
        shown
    }

    /// A short extension may save too little work to wait for, yet complete a page that
    /// makes a fork affordable. Check before `refresh` forgets the reader. A failed
    /// restore sets `pageless` again, with the same place and the same wait in the queue.
    pub(super) fn retry_shared_pages(&mut self, active: &mut [Active]) {
        let Some(id) = self.pageless else { return };
        let Some(i) = active.iter().position(|a| a.q.id == id) else { return };
        let a = &active[i];
        let pages = a.wait.cached / KvPoolConfig::PAGE;
        let advanced = |s: &Shares| active[..i].iter().any(|x| x.q.id == s.with && x.read.min(s.upto) / KvPoolConfig::PAGE > pages);
        if !a.wait.shares.iter().any(advanced) {
            return;
        }
        // No lease may need to compete for another page, even for its last draft window.
        let covered = |x: &Active| {
            let prompt = x.q.req.prompt.len() as Position;
            let last = (prompt + x.q.req.max_new_tokens as Position).saturating_sub(2);
            self.reach(last) <= self.pool.initial_positions(prompt)
        };
        if !active.iter().filter(|x| x.q.id == id || x.lease.is_some()).all(covered) {
            return;
        }
        // Only a restorable checkpoint counts. The pass may have crossed a page
        // without keeping a state there, or a drafter may need a different successor.
        let cached = self.offer(a).best(a.speculates).0;
        if cached / KvPoolConfig::PAGE > pages {
            active[i].wait.cached = cached;
            self.pageless = None;
        }
    }

    /// Gives a slot to every request that waits for one and has no longer anybody to wait for, in
    /// the order they came. In a shared pool of pages a request that finds too few of them keeps its turn:
    /// nobody behind it begins before it, or a long prompt could wait for ever.
    pub(super) fn wake(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<(), EngineError> {
        let (mut i, mut held_up, mut short) = (0, false, SmallVec::new());
        while i < active.len() {
            let others_run = active.iter().any(|a| a.lease.is_some());
            let (ahead, rest) = active.split_at_mut(i);
            let a = &mut rest[0];
            i += 1;
            if a.phase != Phase::Waiting {
                continue;
            }
            // Also behind one that has to wait: what is read by now is nothing to wait for.
            a.wait.refresh(ahead);
            held_up |= self.pageless == Some(a.q.id);
            if held_up {
                a.wait.begun = false;
                short.push(a.q.id);
                continue;
            }
            if a.wait.reader(ahead).is_some() {
                self.begin(sh, a, Instant::now());
                continue;
            }
            match self.restore(sh, a, others_run) {
                Ok(true) => {}
                Ok(false) => {
                    held_up = true;
                    short.push(a.q.id);
                }
                Err(Stop::Cancelled) => {
                    i -= 1;
                    let a = active.remove(i);
                    self.finalize(sh, a, FinishReason::Cancelled);
                }
                // No memory for the prefix it would have resumed from: its own end, and nobody else's.
                Err(Stop::Fatal(e @ EngineError::OutOfMemory(_))) => {
                    i -= 1;
                    let a = active.remove(i);
                    self.starve(sh, a, &e);
                }
                Err(Stop::Fatal(e @ EngineError::TooManyPictures { .. })) => {
                    i -= 1;
                    let a = active.remove(i);
                    self.turn_away(sh, a, &e);
                }
                Err(Stop::Fatal(e)) => return Err(e),
            }
        }
        sh.fifo.short_of_pages(short);
        Ok(())
    }

    /// Restoring → Prefilling: leases a slot and restores the longest cached prefix. Prefill runs in
    /// later turns, if there is anything left to read. `false`: it has to wait for the pages of others, who run.
    fn restore(&mut self, sh: &Shared, a: &mut Active, others_run: bool) -> Result<bool, Stop> {
        a.check(sh)?;
        if !a.wait.short {
            a.state(sh, RequestState::Restoring);
        }
        let t = Instant::now();
        let prompt = &a.q.req.prompt;
        // Where the drafter's rows would not be this prompt's own, the pool sees less of the prompt:
        // up to an id that no history has.
        let shown = self.shown(a);
        let lease = if shown < prompt.len() {
            let longest = self.offer(a).longest();
            let mut less = prompt.clone();
            less[shown] = TokenId::MAX;
            let lease = self.pool.acquire_with(&less, a.q.req.cache, a.speculates, a.q.req.fork_parent, self.backend.as_mut());
            lease.map(|mut lease| {
                lease.known.iter_mut().for_each(|k| k.at_least(longest));
                lease
            })
        } else {
            self.pool.acquire_with(prompt, a.q.req.cache, a.speculates, a.q.req.fork_parent, self.backend.as_mut())
        };
        let lease = match lease {
            Err(StateError::NoPages { .. }) if others_run => {
                self.pageless = Some(a.q.id);
                a.wait.begun = false;
                if !std::mem::replace(&mut a.wait.short, true) {
                    sh.stat(|s| s.waited_for_pages += 1);
                }
                return Ok(false);
            }
            lease => lease.map_err(starved)?,
        };
        if a.q.req.retention.asks() {
            self.pool.retain(&lease, &a.q.req.retention);
        }
        a.slot = lease.slot;
        a.view = self.pool.slot_view(&lease);
        a.ctl.slot_id = lease.slot;
        a.ctl.slot_of_row = [lease.slot; 8];
        if a.ctl.draft_temperature > 0.0 {
            // The slot's draft records, with nothing in them of whoever had the slot before.
            a.ctl.draft_records = self.draft_records + lease.slot as u64 * sampled_drafts::SLOT_BYTES;
            a.ctl.draft_gen = 0;
            for gen in 0..2 {
                self.backend.write(a.ctl.draft_records + gen * sampled_drafts::GEN_BYTES as u64, &[0xFF; sampled_drafts::HEADER_BYTES])?;
            }
        }
        let restored = lease.restored_to;
        let l = prompt.len() as Position;
        self.next_token[lease.slot as usize] = prompt.get(restored as usize).copied();
        a.base = lease.ring_base;
        a.tr.shared_prefix = lease.shared_prefix;
        a.tr.cache = CacheOutcome::classify(restored, lease.shared_prefix, l);
        // The recompute is `[restore point, L − 1)`: the prompt's last token is the first step's.
        a.read = restored;
        a.tr.loss = lease.known.and_then(|k| k.loss(restored, l));
        let note = RestoreNote { cache: a.tr.cache, from: lease.from, loss: a.tr.loss.and_then(|l| l.note()) };
        self.taken[lease.slot as usize] = true;
        a.lease = Some(lease);
        a.usage.cached_tokens = restored as u32;
        sh.stat(|s| {
            s.prompt_tokens += l;
            s.cached_tokens += restored;
        });
        self.begin(sh, a, t);
        let dur = t.elapsed();
        a.tr.restore_us = dur.as_micros() as u64;
        sh.tel.span(SpanKind::Restore, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [restored, a.tr.shared_prefix, l, note.pack()]);
        self.publish_state(sh);
        a.check(sh)?;
        if let Some(desk) = &self.desk {
            may_encode(desk.restored(a), self.cfg.max_new_pictures)?;
        }
        a.state(sh, RequestState::Prefilling);
        a.phase = Phase::Prefill;
        if a.prefill_left() == 0 {
            self.prefilled(a)?;
        }
        Ok(true)
    }

    /// One pass per round, or a part of one. Every stream waits for all of it, so while anything decodes
    /// all segments share the shorter interleaved budget, or the pass is cut into parts that take no longer.
    pub(super) fn read_prompts(&mut self, sh: &Shared, active: &mut Vec<Active>) -> Result<bool, EngineError> {
        if self.cut.is_some() {
            self.read_on(sh, active)?;
            return Ok(true);
        }
        // For each request, the prompt length its rows are needed for first, and where the next one that
        // waits for it wants its passes to end. Whoever waits comes after the one it waits for, and
        // hands on what those who wait for it need.
        let mut need: SmallVec<[Position; 16]> = active.iter().map(|a| a.q.req.prompt.len() as Position - 1).collect();
        let mut stop: SmallVec<[Option<Position>; 16]> = SmallVec::from_elem(None, active.len());
        for i in (0..active.len()).rev().filter(|&i| active[i].phase == Phase::Waiting) {
            if let Some((reader, upto)) = active[i].wait.reader(&active[..i]) {
                need[reader] = need[reader].min(need[i]);
                stop[reader] = Some(stop[reader].map_or(upto, |s| s.min(upto)));
            }
        }
        let most = self.cfg.max_prefill_rows;
        let between = most.min(self.cfg.interleaved_prefill_rows);
        let streams = active.iter().any(|a| a.phase == Phase::Decode);
        // A cut pass cannot consume picture rows or give the encoder a turn between its parts.
        let cuts = if streams && self.desk.as_ref().is_none_or(|desk| desk.idle(active)) { self.bound.prefill_parts() } else { 1 };
        let layered = if cuts > 1 { most.min(self.cfg.layered_prefill_rows) } else { 0 };
        let share = streams.then_some(between.max(layered));
        // How far the pictures let each of them read.
        let upto: SmallVec<[Option<Position>; 16]> = active.iter().map(|a| self.readable(a)).collect();
        let reading = active.iter().enumerate().filter(|(i, a)| a.phase == Phase::Prefill && upto[*i].is_some());
        let reading = reading.map(|(i, a)| Reading { id: i, left: a.prefill_left(), first: need[i] - a.read });
        let mut remaining = share.unwrap_or(self.cfg.max_prefill_rows);
        let mut records = MAX_PASS_CHECKPOINTS;
        let mut indices = SmallVec::<[usize; 16]>::new();
        let mut prompts = SmallVec::<[PrefillRows; 16]>::new();
        // Those whose slot has no memory for its rows, and what they hear.
        let mut starving = SmallVec::<[(usize, EngineError); 2]>::new();
        for i in self.turns.next(reading) {
            let a = &active[i];
            let lease = a.lease.as_ref().expect("a request that reads has a slot");
            let start = a.read;
            let last = stop[i].into_iter().chain(upto[i]).min().expect("it can read");
            let len = pass_rows(start, last, remaining, |s, max| self.pool.prefill_pass_rows(lease, s, max));
            let checkpoints = self.pool.wanted_checkpoints(lease, start, len);
            // The pool sizes a segment for an empty staging buffer. Defer it if earlier
            // segments used the records it needs, without discarding any checkpoints.
            let Some(left) = records.checked_sub(checkpoints.count() as usize) else { continue };
            match self.pool.ensure_kv(lease, start + len as Position, self.backend.as_mut()).map_err(starved) {
                Ok(()) => {}
                Err(e @ EngineError::OutOfMemory(_)) => {
                    starving.push((i, e));
                    continue;
                }
                Err(e) => return Err(e),
            }
            records = left;
            let ring_out = (a.base + 1) % self.ring_entries;
            prompts.push(PrefillRows { start, len, checkpoints, ring_in: a.base, ring_out, mtp: a.speculates });
            indices.push(i);
            remaining -= len;
            if remaining == 0 || !self.bound.packs_prefill() {
                break;
            }
        }
        self.publish_memory(sh);
        if !prompts.is_empty() {
            let mut pass = PrefillPass::new(&prompts)?;
            let pictures = self.desk.as_ref().map(|desk| (desk.counting, desk.place(pass, &indices, active)));
            if let Some((counting, [trunk, drafter])) = &pictures {
                pass = pass.with_pictures(PassPictures { counting: *counting, trunk, drafter });
            }
            self.place(indices.iter().map(|&i| &active[i]), false)?;
            let t = Instant::now();
            self.stage_prefill(pass, &indices, active)?;
            // As many parts as there would be passes: none takes longer than one of those.
            let parts = if layered > between { pass.rows().div_ceil(between).min(cuts) } else { 1 };
            if parts > 1 {
                let readers = indices.iter().map(|&i| (active[i].q.id, stop[i])).collect();
                self.cut = Some(CutPass { prompts, readers, parts, done: 0, took: t.elapsed() });
                self.read_on(sh, active)?;
            } else {
                self.bound.emit_prefill_pass(pass, self.backend.as_mut())?;
                self.backend.sync()?;
                sh.stat(|s| s.prefill_passes += 1);
                for (&i, segment) in indices.iter().zip(pass.segments()) {
                    self.commit_segment(sh, &mut active[i], segment, stop[i], (t, Duration::ZERO))?;
                }
            }
        }
        // Last, and from the back: until here the others are found by their places.
        let read = !indices.is_empty();
        let ended = !starving.is_empty();
        starving.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        for (i, e) in starving {
            let a = active.remove(i);
            self.starve(sh, a, &e);
        }
        Ok(read || ended)
    }

    /// The next part of the pass that is cut, or all that is left of it if nothing decodes any more. Behind the
    /// last one its rows are the slots'.
    fn read_on(&mut self, sh: &Shared, active: &mut [Active]) -> Result<(), EngineError> {
        let Some(mut cut) = self.cut.take() else { return Ok(()) };
        let t = Instant::now();
        let place = |id| active.iter().position(|a| a.q.id == id).expect("a request stays until its pass has ended");
        let indices: SmallVec<[usize; 16]> = cut.readers.iter().map(|r| place(r.0)).collect();
        let pass = PrefillPass::new(&cut.prompts)?;
        // The step before had its own slot records there.
        self.place(indices.iter().map(|&i| &active[i]), false)?;
        let streams = active.iter().any(|a| a.phase == Phase::Decode);
        let end = if streams { cut.done + 1 } else { cut.parts };
        self.bound.emit_prefill_parts(pass, PassParts { first: cut.done, end, of: cut.parts }, self.backend.as_mut())?;
        self.backend.sync()?;
        if end < cut.parts {
            // The streams waited for these prompts. The rows are counted with the last part.
            for &i in &indices {
                let a = &active[i];
                sh.tel.span(SpanKind::PrefillChunk, a.mode(self.lossy), a.q.id.0, a.slot, t, t.elapsed(), [a.read, 0, a.tr.chunks.len() as u64, 0]);
            }
            cut.done = end;
            cut.took += t.elapsed();
            self.cut = Some(cut);
            return Ok(());
        }
        sh.stat(|s| s.prefill_passes += 1);
        for ((&i, segment), reader) in indices.iter().zip(pass.segments()).zip(&cut.readers) {
            self.commit_segment(sh, &mut active[i], segment, reader.1, (t, cut.took))?;
        }
        Ok(())
    }

    /// Up to where the prompt of `a` can be read now: to its last token, if no picture is in the way.
    fn readable(&self, a: &Active) -> Option<Position> {
        match &self.desk {
            Some(desk) if !a.q.req.pictures.is_empty() => desk.readable(a),
            _ => Some(a.q.req.prompt.len() as Position - 1),
        }
    }

    /// Pack input rows in the same order as the slot records placed for the pass.
    fn stage_prefill(&mut self, pass: PrefillPass<'_>, indices: &[usize], active: &[Active]) -> Result<(), EngineError> {
        let prompts = pass.prompts();
        let mtp = prompts.iter().any(|p| p.mtp);
        let mut ids = Vec::with_capacity(pass.rows() as usize * if mtp { 8 } else { 4 });
        let mut bitmaps = Vec::with_capacity(prompts.len() * 16);
        // The device knows `[IMG]`, and no marks.
        let img = self.desk.as_ref().map_or(0, |desk| desk.spec.image);
        let tokens = |i: usize, p: &PrefillRows, shift: usize| {
            let start = p.start as usize + shift;
            active[i].q.req.prompt[start..start + p.len as usize].iter().flat_map(|&t| unmarked(t, img).to_le_bytes())
        };
        for (&i, p) in indices.iter().zip(prompts) {
            ids.extend(tokens(i, p, 0));
            bitmaps.extend(p.checkpoints.0.to_le_bytes());
        }
        if mtp {
            // A packed successor array must never pair a tail with the next slot's first id.
            if let [p] = prompts {
                ids.extend(unmarked(active[indices[0]].q.req.prompt[p.start as usize + p.len as usize], img).to_le_bytes());
            } else {
                for (&i, p) in indices.iter().zip(prompts) {
                    ids.extend(tokens(i, p, 1));
                }
            }
        }
        self.backend.write(self.control.ids, &ids)?;
        self.backend.write(self.control.checkpoint_bitmap, &bitmaps)?;
        Ok(())
    }

    /// `t` is when the pass began, or its last part; the parts before that took `before`.
    fn commit_segment(
        &mut self,
        sh: &Shared,
        a: &mut Active,
        segment: PrefillSegment,
        stop: Option<Position>,
        (t, before): (Instant, Duration),
    ) -> Result<(), EngineError> {
        let PrefillRows { start, len, checkpoints, ring_out, .. } = segment.prompt;
        let end = start as usize + len as usize;
        let last = a.q.req.prompt.len() as Position - 1;
        let i = a.tr.chunks.len();
        let lease = a.lease.as_mut().unwrap();
        self.pool.absorb_checkpoints_at(lease, segment.record, &checkpoints.positions(start), self.backend.as_mut())?;
        self.pool.commit(lease, &a.q.req.prompt[start as usize..end], end as Position);
        self.next_token[a.slot as usize] = Some(a.q.req.prompt[end]);
        if stop == Some(end as Position) && end as Position != last {
            // Others start here, now and later: more than the tail checkpoint a pass leaves.
            self.pool.store_checkpoint(lease, end as Position, CheckpointKind::Turn, ring_out as u8, self.backend.as_mut())?;
        }
        a.base = ring_out;
        a.read = end as Position;
        let dur = t.elapsed();
        let us = (before + dur).as_micros() as u64;
        a.tr.chunks.push(ChunkRecord { start, rows: len, dur_us: us });
        if sh.tel.enabled() {
            sh.tel.prefill_chunk.observe(us);
            LiveCounters::add(&sh.tel.live.prefill_rows, len as u64);
        }
        sh.tel.span(SpanKind::PrefillChunk, a.mode(self.lossy), a.q.id.0, a.slot, t, dur, [start, len as u64, i as u64, 0]);
        if a.prefill_left() == 0 {
            self.prefilled(a)?;
        }
        Ok(())
    }

    /// The slot holds the prompt but for its last token: the request decodes from here on. That
    /// token is the input of its first step — a window of one row at position L − 1, like any other
    /// step — whose sample is the first token.
    ///
    /// The state at L − 1 is worth a checkpoint of its own, off the grid: a repeat of the prompt
    /// resumes there and starts with that step, instead of the up to 63 rows from the last grid
    /// position, which cost a prefill pass (ADR-006).
    fn prefilled(&mut self, a: &mut Active) -> Result<(), EngineError> {
        let end = a.q.req.prompt.len() as Position - 1;
        let lease = a.lease.as_mut().unwrap();
        if lease.restored_to < end {
            self.pool.store_checkpoint(lease, end, CheckpointKind::Turn, a.base as u8, self.backend.as_mut())?;
        }
        // `commit_row` 0: the state at `ring_base` is stored in full (`SPK_GDP_FACTOR_COMMIT`).
        (a.ctl.position, a.ctl.context_len, a.ctl.ring_base, a.ctl.commit_row) = (end, end, a.base, 0);
        a.ctl.window_ids[0] = a.q.req.prompt[end as usize];
        (a.ctl.rows, a.ctl.k_drafts) = (1, 0);
        // The block changed on the host: the first step writes it.
        self.displace(a.q.id);
        a.timings.prefill = a.t_admit.elapsed();
        // The slot has their rows, and nobody needs the pixels any more.
        a.q.req.pictures = vec![];
        // Behind the streams that wait for their next step already.
        a.stepped = self.programs + 1;
        a.phase = Phase::Decode;
        Ok(())
    }
}

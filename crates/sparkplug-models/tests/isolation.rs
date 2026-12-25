//! ISO-1…ISO-11: at seam S1, with 1, 4, 8 and 16 slots, every stream is bit for bit the stream it is
//! alone.
//!
//! A case is drawn from a seed: how the engine is set up, and more requests than it has slots.
//! Each request first runs alone, on a fresh engine with one slot. Then all of them run together,
//! and each has to have what it had alone:
//!
//! - what a step finds: its window, the KV rows and indexer keys of every committed position, and
//!   the GDP state after the last of them;
//! - what it computes: the GDP state after each row of the window, the readout and the head's output
//!   for it, and the drafts for the next one;
//! - what the client gets: the tokens, their logprobs, the finish reason;
//! - what it leaves in its slot: the state above and the checkpoints.
//!
//! **Who picks the windows.** In ISO-1 to ISO-6 the requests do. Every program drafts at their K
//! (`KPolicy::Fixed`), a request takes the same steps alone and together, and they are compared step by step.
//! In ISO-7 to ISO-11 the engine does, as it is meant to run: each program has as many drafts as pay for its
//! slots (`KPolicy::Priced`), host drafters propose windows of their own, some requests say what they expect to
//! answer, which is drafted from the first token on, and constraints cut the drafts and go on with text that is
//! certain. How the tokens of a request fall into steps then depends on who runs beside it. What each
//! *position* of its conversation has does not, and that is compared: with the request alone at K = 0, and, for
//! the drafter, alone at a K of its own.
//!
//! A program that reaches the wrong slot, block or row computes with another conversation's
//! numbers, or leaves its own state unwritten. Either differs in that step or in the next one, also
//! when the tokens stay the same. ISO-4, ISO-5 and ISO-10 plant such faults and expect them to be found.
//!
//! A program has as many rows for every entry as the one with the most drafts needs. The rows an
//! entry has beyond its own drafts are there only because of its neighbours, and nothing of them
//! may reach its stream. In half of the cases, and in ISO-6, they are made as different as can be.
//!
//! **Whose memory the KV rows are in.** Each case runs twice: with memory of its own for every slot, and with one pool
//! of pages for all of them (ADR-017), which has room for every conversation in some cases and in others has them
//! wait for each other. There a slot's rows are found through its page table, a prefix that several requests have is
//! the same pages for all of them, and the guard refuses a launch that writes into one of those.
//!
//! `SPARKPLUG_ISOLATION_CASES=n` runs `n` times the cases.
mod common;

use std::collections::{BTreeMap, HashMap};
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use common::{
    artifact, committed_gdp_state, directed_each, form, guessing, hybrid, proposals, quoting, step_entries, HostPlan, Pair, Rule, Ruled, HALF, THIRD,
};
use sparkplug_core::arch::{StateGeometry, WindowLimits};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{
    emitted_tokens, finish_reason, CostLine, EngineConfig, EngineParts, Event, FinishReason, GenerateRequest, Generation, HeadConfig, Health,
    HostDrafterFactory, KPolicy, Precapture, StepCosts, MAX_STEP_BATCH,
};
use sparkplug_core::error::BackendError;
use sparkplug_core::ids::{Position, RecipeId, SlotId, TokenId};
use sparkplug_core::numerics::f32_to_bf16_bytes;
use sparkplug_core::reference::k09::GdpState;
use sparkplug_core::state::{KvPoolConfig, Outcome, PoolStats};
use sparkplug_core::telemetry::HeadFallback;
use sparkplug_core::testing::{SharedBackend, SharedPool};
use sparkplug_core::weights::HostRegion;
use sparkplug_core::{CachePolicy, Engine, HostStatePool, ModelArch, PoolConfig, SamplingParams, StatePool};
use sparkplug_format::fixture::{Rng, VOCAB};
use sparkplug_format::MemStore;
use sparkplug_models::arch_with_window;

/// Which requests a case has. Only slots that are alike share a program, but for who samples them: a case of one
/// kind has programs over every slot, a mixed one has several programs side by side, and some of both samplers.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// Sampled in the program, which drafts and verifies up to two tokens for each.
    Drafting,
    /// Sampled by the host, with drafts.
    Host,
    /// One token a step.
    Plain,
    Mixed,
}

/// How the engine of a case is set up.
#[derive(Debug, Clone)]
struct Setup {
    slots: u32,
    kind: Kind,
    step_batch: u32,
    /// `Fixed`: the requests pick their windows. Otherwise the engine does, with host drafters.
    policy: KPolicy,
    window: WindowLimits,
    default_k: u8,
    head: HeadConfig,
    dual_stream: bool,
    /// Step programs as replayed graphs, or launch by launch.
    graphs: bool,
    max_prefill_rows: u32,
    max_context: u32,
    checkpoint_budget: u64,
    /// The rows of a program that no entry verifies read out as zeros. All logits are alike there:
    /// a screen keeps every token, more than a cap below the vocabulary allows.
    blank_padding: bool,
    /// The positions of the KV pool that the slots share; `None`: each has memory of its own.
    kv_pool: Option<u64>,
}

/// A request of a case. Its sampling seed is its own: the trace knows it by that.
#[derive(Debug, Clone)]
struct Ask {
    request: GenerateRequest,
    /// What it emits alone at K = 0.
    truth: Vec<TokenId>,
    /// The share of its MTP drafts that a test makes right; most of the others it makes wrong. The
    /// tiny drafter's own are hardly ever accepted.
    right: f32,
    /// What its host drafter does, where the engine has one for it.
    plan: HostPlan,
    /// It says what an [`endless`] form allows.
    rule: Option<Pair>,
    /// The client goes away once it has this many tokens.
    leaves: Option<usize>,
    /// The tokens it emits at least, so that it still decodes when the last request starts to.
    stays: usize,
}

/// What host drafters do: leave it to the MTP drafter, or propose windows of any length, right and wrong
/// ones, certain of them, fairly sure, in doubt, or not able to tell.
const PLANS: [HostPlan; 5] = [
    proposals(&[(0, 0)]),
    proposals(&[(7, 7), (0, 0), (3, 2), (0, 0), (0, 0)]),
    HostPlan { windows: &[(2, 1), (5, 5), (0, 0), (0, 0)], sure: Some(0.9) },
    HostPlan { windows: &[(1, 0), (4, 4), (7, 3)], sure: Some(0.6) },
    HostPlan { windows: &[(0, 0), (0, 0), (2, 2)], sure: None },
];

impl Ask {
    fn speculates(&self, s: &Setup) -> bool {
        self.request.k.unwrap_or(s.default_k) > 0
    }

    /// The draft planted for the token at `at` of the conversation; `None` leaves the drafter's.
    fn draft(&self, at: usize) -> Option<TokenId> {
        let truth = *self.truth.get(at.checked_sub(self.request.prompt.len())?)?;
        match Rng::new(self.request.sampling.seed.rotate_left(17) ^ at as u64).uniform() {
            u if u < self.right => Some(truth),
            u if u < 0.9 => Some((truth + 1) % VOCAB as u32),
            _ => None,
        }
    }
}

/// One step of one request. Digests stand for bytes.
#[derive(Debug, Clone)]
struct Step {
    position: Position,
    /// The input token and the drafts the step verifies.
    window: Vec<TokenId>,
    /// KV rows and indexer keys of each layer, up to `position`; then the GDP state there.
    state: Vec<u64>,
    /// The GDP state after each row of the window.
    after: Vec<u64>,
    /// For each row of the window, the trunk's readout and the logits from it ([`Watch::readout`]).
    readout: Vec<u64>,
    /// Where the next step starts, and the drafter's own drafts for it, each with the hidden state it
    /// was read from.
    next: Position,
    drafts: Vec<(TokenId, u64)>,
    /// The control block the step starts from. It tells where in the slot's ring the GDP states are,
    /// which depends on how the prompt was prefilled.
    ctl: SpkStepCtl,
}

impl Step {
    /// What this step has that it did not have alone.
    fn difference(&self, alone: &Step) -> Option<String> {
        if (self.position, &self.window) != (alone.position, &alone.window) {
            return Some(format!("the window {:?} at {}, alone {:?} at {}", self.window, self.position, alone.window, alone.position));
        }
        if let Some(i) = (0..alone.state.len()).find(|&i| self.state[i] != alone.state[i]) {
            return Some(format!("{} before position {}", part(i, alone.state.len()), self.position));
        }
        if let Some(r) = (0..alone.after.len()).find(|&r| self.after.get(r) != Some(&alone.after[r])) {
            return Some(format!("the GDP state after row {r} at position {}", self.position));
        }
        if let Some(r) = (0..alone.readout.len()).find(|&r| self.readout.get(r) != Some(&alone.readout[r])) {
            return Some(format!("the readout of row {r} at position {}", self.position));
        }
        // A program drafts as far as any of its entries can use: at least as far as alone.
        let d = (0..alone.drafts.len()).find(|&d| self.drafts.get(d) != Some(&alone.drafts[d]))?;
        Some(format!("draft {d} after position {}", self.position))
    }
}

/// The name of part `i` of the `n` of [`Step::state`].
fn part(i: usize, n: usize) -> String {
    if i + 1 == n {
        "the GDP state".into()
    } else {
        format!("the {} of KV layer {}", ["rows", "keys"][i % 2], i / 2)
    }
}

/// A wrong index, planted in a run.
#[derive(Debug, Clone, Copy)]
enum Fault {
    /// In the `FAULTY`-th program over as many slots as one takes, the `launch`-th launch that takes
    /// slot records finds at `entry` the record of the slot `by` places on.
    Record { launch: usize, entry: usize, by: u32 },
    /// In the same program, from the first launch that takes slot records up to the head, two
    /// entries have changed places: control blocks and records, which agree with each other.
    Places(usize, usize),
    /// The prefill segment for `source` finds the record of `slot`.
    Prefill { source: SlotId, slot: SlotId },
}

/// By then every slot has stepped, and none is done.
const FAULTY: usize = 3;

/// The step program that is running.
#[derive(Default)]
struct Program {
    ctl: Dev,
    slot: Dev,
    /// The request of each entry, by its seed.
    seeds: Vec<u64>,
    /// Launches that took slot records so far.
    state_launches: usize,
    head_done: bool,
}

/// What a run writes down and changes at each launch.
struct Watch {
    geom: StateGeometry,
    /// The slot records, as the pool has them.
    views: Vec<SpkSlotView>,
    /// The entries of the largest program there can be.
    full: usize,
    /// The requests by seed, and the KV layers each keeps: without drafts, not the drafter's.
    asks: HashMap<u64, (Ask, usize)>,
    steps: HashMap<u64, Vec<Step>>,
    /// The request that decoded last in each slot.
    last: HashMap<SlotId, u64>,
    program: Program,
    /// Step programs by their number of entries, and those that the host samples though K14 could sample some of their
    /// entries.
    programs: BTreeMap<usize, usize>,
    shared: usize,
    blank_padding: bool,
    /// The rows of the programs that no entry verified.
    padding: usize,
    fault: Option<Fault>,
    /// The clients that go away before the end ([`Ask::leaves`]), and what those that are gone got.
    leaving: HashMap<u64, (usize, Generation)>,
    gone: HashMap<u64, Vec<Event>>,
}

fn digest(parts: &[&[u8]]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    parts.iter().for_each(|p| h.write(p));
    h.finish()
}

fn block(b: &SharedBackend, ctl: Dev, entry: usize) -> SpkStepCtl {
    SpkStepCtl::from_bytes(&b.read_bytes(ctl + (entry * SpkStepCtl::BYTES) as u64, SpkStepCtl::BYTES))
}

impl Watch {
    fn launch(&mut self, call: &KernelCall<'_>, b: &mut SharedBackend) -> Result<(), BackendError> {
        match call {
            KernelCall::EmbedGather(a) if a.streams != 0 && a.ids == 0 => self.begin(a.ctl, step_entries(call).unwrap() as usize, b),
            KernelCall::HeadScreen(a) if a.ctl != 0 && !self.program.head_done => self.pad(a, b)?,
            _ => {}
        }
        let planted = self.plant(call, b)?;
        let ran = b.launch(call);
        if let Some((at, was)) = planted {
            b.write(at, &was)?;
        }
        ran?;
        match call {
            // A step that falls back to the full head runs it a second time.
            KernelCall::HeadScreen(a) if a.ctl != 0 && !self.program.head_done => self.readout(a, b),
            KernelCall::HeadScreen(a) if a.argmax_out != 0 && a.shortlist != 0 => self.drafts(a, b)?,
            _ => {}
        }
        Ok(())
    }

    /// KV rows and indexer keys of the first `n` positions in `slot`, for `layers` layers. With a page table: of those
    /// that it has pages for.
    fn kv(&self, b: &SharedBackend, slot: SlotId, layers: usize, n: usize) -> Vec<Vec<u8>> {
        let (v, g) = (&self.views[slot as usize], &self.geom);
        let kv = (0..layers).flat_map(|l| [(v.kv_rows[l], g.kv_row_bytes), (v.index_keys[l], g.index_key_bytes)]);
        if v.page_table == 0 {
            return kv.map(|(at, row)| b.read_bytes(at, n * row as usize)).collect();
        }
        let page = 1usize << SPK_KV_PAGE_SHIFT;
        let names = b.read_bytes(v.page_table, n.div_ceil(page) * 4);
        let names = names.chunks_exact(4).map(|p| u32::from_le_bytes(p.try_into().unwrap())).take_while(|&p| p != SPK_KV_PAGE_UNMAPPED);
        // The rows of the first `n` positions that a page has.
        let pages: Vec<(u64, usize)> = names.enumerate().map(|(i, p)| (p as u64 * page as u64, page.min(n - i * page))).collect();
        kv.map(|(at, row)| pages.iter().flat_map(|&(p, rows)| b.read_bytes(at + p * row as u64, rows * row as usize)).collect()).collect()
    }

    /// The GDP state a step with the control block `ctl` starts from, as a checkpoint would have it.
    /// The ring has some states only as the factors of their update (`SPK_GDP_FACTOR_COMMIT`).
    fn gdp(&self, b: &SharedBackend, ctl: &SpkStepCtl) -> u64 {
        let bytes = |st: GdpState| st.s.iter().flat_map(|v| v.to_le_bytes()).chain(f32_to_bf16_bytes(&st.conv)).collect::<Vec<u8>>();
        digest(&[&committed_gdp_state(b, &self.views[ctl.slot_id as usize], ctl).into_iter().flat_map(bytes).collect::<Vec<u8>>()])
    }

    /// The GDP state after each row of the window `ctl` has had computed: what the next step starts
    /// from if this one keeps the rows up to there.
    fn after(&self, b: &SharedBackend, ctl: &SpkStepCtl) -> Vec<u64> {
        let ring_base = |r: u32| (ctl.ring_base + r + 1) % self.geom.ring_entries as u32;
        let next = |r: u32| SpkStepCtl { position: ctl.position + r as Position + 1, ring_base: ring_base(r), commit_row: r, ..*ctl };
        (0..=ctl.k_drafts).map(|r| self.gdp(b, &next(r))).collect()
    }

    /// A step program starts: what each entry finds, in the slot its control block names.
    fn begin(&mut self, ctl: Dev, entries: usize, b: &SharedBackend) {
        self.program = Program { ctl, ..Default::default() };
        *self.programs.entry(entries).or_default() += 1;
        let mut in_graph = 0;
        for e in 0..entries {
            let c = block(b, ctl, e);
            let k = c.k_drafts as usize;
            assert_eq!(c.context_len, c.position);
            let kv = self.kv(b, c.slot_id, self.asks[&c.request_seed].1, c.position as usize);
            let state = kv.iter().map(|s| digest(&[s])).chain([self.gdp(b, &c)]).collect();
            let window = c.window_ids[..=k].to_vec();
            let step = Step { position: c.position, window, state, after: vec![], readout: vec![], next: 0, drafts: vec![], ctl: c };
            self.steps.entry(c.request_seed).or_default().push(step);
            self.last.insert(c.slot_id, c.request_seed);
            self.program.seeds.push(c.request_seed);
            let request = &self.asks[&c.request_seed].0.request;
            in_graph += request.sampling.in_graph(request.logprobs) as usize;
            // Its client goes away here, not whenever a thread gets to it: a case is the same
            // each time it runs.
            let emitted = c.position as usize + 1 - request.prompt.len();
            if self.leaving.get(&c.request_seed).is_some_and(|(n, _)| emitted >= *n) {
                let (_, mut client) = self.leaving.remove(&c.request_seed).unwrap();
                self.gone.insert(c.request_seed, std::iter::from_fn(|| client.events.try_recv().ok()).collect());
            }
        }
        self.shared += (in_graph > 0 && in_graph < entries) as usize;
    }

    fn step(&mut self, entry: usize) -> &mut Step {
        self.steps.get_mut(&self.program.seeds[entry]).and_then(|s| s.last_mut()).expect("the step of an entry")
    }

    /// The rows after an entry's own drafts are nobody's: counts them, and blanks them if the case
    /// is one that does.
    fn pad(&mut self, a: &SpkHeadArgs, b: &mut SharedBackend) -> Result<(), BackendError> {
        let (entries, x) = (self.program.seeds.len(), a.head.k as usize * 2);
        let window = a.rows as usize / entries;
        for e in 0..entries {
            let own = 1 + block(b, a.ctl, e).k_drafts as usize;
            self.padding += window - own;
            if self.blank_padding {
                b.write(a.x + ((e * window + own) * x) as u64, &vec![0; (window - own) * x])?;
            }
        }
        Ok(())
    }

    /// The rows an entry verifies. The trunk is done with them when the head is. What a head has for them is written
    /// down by token, and a screen has nothing for those it drops. One that is not lossy keeps all the tokens of the
    /// fixture, so a row is the same whichever head a program has: a request that K14 samples from the candidates
    /// when it is alone may be with some that the host samples from all logits.
    fn readout(&mut self, a: &SpkHeadArgs, b: &SharedBackend) {
        self.program.head_done = true;
        let entries = self.program.seeds.len();
        for e in 0..entries {
            let c = block(b, a.ctl, e);
            let row = |r: usize| {
                let at = |dev: Dev, width: usize| dev + ((e * a.rows as usize / entries + r) * width) as u64;
                let (x, n) = (a.head.k as usize * 2, a.head.n as usize * 4);
                let logits = if a.ops & SPK_HEAD_SCREEN != 0 {
                    let (cap, kept) = (a.cap as usize * 4, c.cand_count[r].min(a.cap) as usize * 4);
                    let [ids, exact] = [a.cand_ids, a.cand_logits].map(|dev| b.read_bytes(at(dev, cap), kept));
                    let mut logits = vec![0xff; n];
                    for (id, logit) in ids.chunks_exact(4).zip(exact.chunks_exact(4)) {
                        let id = u32::from_le_bytes(id.try_into().unwrap()) as usize;
                        logits[id * 4..][..4].copy_from_slice(logit);
                    }
                    logits
                } else {
                    b.read_bytes(at(a.logits, n), n)
                };
                digest(&[&b.read_bytes(at(a.x, x), x), &logits])
            };
            let after = self.after(b, &c);
            let step = self.step(e);
            (step.after, step.readout) = (after, (0..=c.k_drafts as usize).map(row).collect());
        }
    }

    /// One draft of every entry: the drafter's is written down, and the planted one takes its place.
    fn drafts(&mut self, a: &SpkHeadArgs, b: &mut SharedBackend) -> Result<(), BackendError> {
        let j = (a.argmax_out - self.program.ctl - SpkStepCtl::window_id_offset(1)) as usize / 4;
        for e in 0..self.program.seeds.len() {
            let (c, x) = (block(b, self.program.ctl, e), a.head.k as usize * 2);
            let from = digest(&[&b.read_bytes(a.x + (e * x) as u64, x)]);
            // A step that is redone for one of its entries drafts again for all.
            let step = self.step(e);
            step.next = c.position;
            step.drafts.truncate(j);
            step.drafts.push((c.window_ids[1 + j], from));
            if let Some(token) = self.asks[&c.request_seed].0.draft(c.position as usize + 1 + j) {
                b.write(a.argmax_out + e as u64 * a.argmax_stride as u64, &token.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Plants the fault where it is due. A record it replaced is returned: it goes back after the
    /// launch.
    fn plant(&mut self, call: &KernelCall<'_>, b: &mut SharedBackend) -> Result<Option<(Dev, Vec<u8>)>, BackendError> {
        let (ctl, records) = match call {
            KernelCall::GdpDecode(a) => (a.ctl, a.slot),
            KernelCall::GdpPrefill(a) => (0, a.slot),
            KernelCall::DsaIndex(a) => (a.ctl, a.slot),
            KernelCall::SmqaAttend(a) => (a.ctl, a.slot),
            _ => (0, 0),
        };
        let p = &mut self.program;
        if ctl != 0 {
            p.slot = records;
            p.state_launches += 1;
        }
        let due = p.seeds.len() == self.full && self.programs[&self.full] == FAULTY;
        let (at, slot) = match self.fault {
            Some(Fault::Record { launch, entry, by }) if due && ctl != 0 && p.state_launches == launch + 1 => {
                (entry, (block(b, p.ctl, entry).slot_id + by) % self.views.len() as SlotId)
            }
            Some(Fault::Prefill { source, slot }) if records != 0 && ctl == 0 => {
                if b.read_bytes(records, SpkSlotView::BYTES) != self.views[source as usize].to_bytes() {
                    return Ok(None);
                }
                (0, slot)
            }
            Some(Fault::Places(x, y)) if due => {
                let head = matches!(call, KernelCall::HeadScreen(a) if a.ctl != 0 && !p.head_done);
                if head || (ctl != 0 && p.state_launches == 1) {
                    for (dev, bytes) in [(p.ctl, SpkStepCtl::BYTES), (p.slot, SpkSlotView::BYTES)] {
                        let [x, y] = [x, y].map(|e| dev + (e * bytes) as u64);
                        let (was_x, was_y) = (b.read_bytes(x, bytes), b.read_bytes(y, bytes));
                        b.write(x, &was_y)?;
                        b.write(y, &was_x)?;
                    }
                }
                return Ok(None);
            }
            _ => return Ok(None),
        };
        let at = records + (at * SpkSlotView::BYTES) as u64;
        let was = b.read_bytes(at, SpkSlotView::BYTES);
        b.write(at, &self.views[slot as usize].to_bytes())?;
        Ok(Some((at, was)))
    }
}

/// The reference backend with a watch on every launch. It replays graphs itself, launch by launch,
/// so that the watch sees a replayed program like an issued one.
struct Watched {
    inner: SharedBackend,
    watch: Arc<Mutex<Watch>>,
    graphs: Vec<Vec<OwnedCall>>,
    capture: Option<Vec<OwnedCall>>,
}

impl Backend for Watched {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        assert!(self.capture.is_none(), "a step program copies nothing");
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        if let Some(calls) = &mut self.capture {
            calls.push(OwnedCall::of(call));
            return Ok(());
        }
        self.watch.lock().unwrap().launch(call, &mut self.inner)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.capture = Some(vec![]);
        Ok(())
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.graphs.push(self.capture.take().expect("a capture in progress"));
        Ok(GraphId(self.graphs.len() as u32 - 1))
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        let mut watch = self.watch.lock().unwrap();
        self.graphs[g.0 as usize].iter().try_for_each(|c| watch.launch(&c.as_call(), &mut self.inner))
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        self.inner.pages_named(arrays, names)
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
    fn max_window_rows(&self) -> u32 {
        self.inner.max_window_rows()
    }
    fn max_program_rows(&self) -> u32 {
        self.inner.max_program_rows()
    }
}

/// What a slot holds when all requests are done.
struct Left {
    /// The request that decoded in it last, as an index; `None` for a slot nobody used.
    request: Option<usize>,
    /// Empty if the pool has given the conversation up, for the checkpoint records it held.
    history: Vec<TokenId>,
    /// [`Watch::kv`] of the first `rows` positions: all that the conversation has fed; if its client is
    /// gone and the pool has given it up, up to the last step.
    rows: usize,
    kv: Vec<Vec<u8>>,
    /// The GDP state after each row of the last step.
    gdp: Vec<u64>,
    /// The whole ring, if nobody used the slot.
    ring: Vec<u8>,
    /// The checkpoints: position and digest.
    checkpoints: Vec<(Position, u64)>,
}

/// How often a run, or all cases of a test, had something the tests are about.
type Seen = BTreeMap<&'static str, u64>;

/// What a run was, request by request and slot by slot.
struct Run {
    events: Vec<Vec<Event>>,
    steps: Vec<Vec<Step>>,
    slots: Vec<Left>,
    seen: Seen,
    /// The programs over as many slots as one takes.
    full: u64,
}

/// The tiny model with windows of `window`.
fn model(window: WindowLimits) -> (Arc<MemStore>, Arc<dyn ModelArch>) {
    type Models = Mutex<HashMap<WindowLimits, (Arc<MemStore>, Arc<dyn ModelArch>)>>;
    static MODELS: OnceLock<Models> = OnceLock::new();
    let mut models = MODELS.get_or_init(Models::default).lock().unwrap();
    let new = || {
        let store = Arc::new(MemStore::from_bytes(artifact(RecipeId::W25_INT4_MXFP8)).unwrap());
        let arch: Arc<dyn ModelArch> = arch_with_window(store.as_ref(), &Default::default(), window).unwrap();
        (store, arch)
    };
    models.entry(window).or_insert_with(new).clone()
}

/// Whether the hybrid drafter that ships serves `asks`, instead of the plans they have.
fn shipped(asks: &[Ask]) -> bool {
    asks[0].request.sampling.seed >> 8 & 1 == 1
}

/// The host drafters of an engine that serves `asks`. The one that ships has read what all of them emit, but
/// for ten tokens in forty.
fn drafters(asks: &[Ask]) -> HostDrafterFactory {
    if shipped(asks) {
        let told = asks.iter().flat_map(|a| &a.truth).enumerate();
        return quoting(told.map(|(i, &t)| if i % 40 < 30 { t } else { (t + 1) % VOCAB as u32 }).collect(), hybrid());
    }
    directed_each(asks.iter().map(|a| ([&a.request.prompt[..], &a.truth].concat(), a.plan)).collect()).0
}

/// Runs `asks` on an engine of its own, all submitted before it starts on the first. An error is a
/// request that did not get to its end.
fn run(s: &Setup, asks: &[Ask], fault: Option<Fault>, guarded: bool) -> Result<Run, String> {
    let (weights, arch) = model(s.window);
    let geom = arch.state_geometry();
    let mut backend = SharedBackend::new();
    backend.0.lock().unwrap().mem_mut().guard_slots(guarded);
    let pool = PoolConfig { slots: s.slots, capacity_tokens: s.max_context as u64, checkpoint_budget: s.checkpoint_budget, turn_keep: 8 };
    let mut pool = match s.kv_pool {
        Some(positions) => HostStatePool::shared(geom, pool, KvPoolConfig::of(positions), &mut backend).unwrap(),
        None => HostStatePool::new(geom, pool, &mut backend).unwrap(),
    };
    // A lease tells where a slot is; one that failed leaves the slot as it was. A small pool of pages has none for all slots.
    let mut lease = pool.acquire(&[0], CachePolicy::Bypass, &mut backend).unwrap();
    let own = lease.slot;
    let view = |slot| {
        lease.slot = slot;
        pool.slot_view(&lease)
    };
    let views = (0..s.slots).map(view).collect();
    lease.slot = own;
    pool.release(lease, Outcome::Faulted);
    let pool = SharedPool::new(pool);
    let layers = |a: &Ask| geom.kv_layers as usize - !a.speculates(s) as usize;
    let seed = |a: &Ask| a.request.sampling.seed;
    let watch = Watch {
        geom,
        views,
        full: s.slots.min(MAX_STEP_BATCH) as usize,
        asks: asks.iter().map(|a| (seed(a), (a.clone(), layers(a)))).collect(),
        steps: HashMap::new(),
        last: HashMap::new(),
        program: Program::default(),
        programs: BTreeMap::new(),
        shared: 0,
        blank_padding: s.blank_padding,
        padding: 0,
        fault,
        leaving: HashMap::new(),
        gone: HashMap::new(),
    };
    let watch = Arc::new(Mutex::new(watch));
    let cfg = EngineConfig {
        max_context: s.max_context,
        max_concurrency: s.slots,
        step_batch: s.step_batch.min(MAX_STEP_BATCH),
        default_k: s.default_k,
        k_policy: s.policy,
        full_k_batch: MAX_STEP_BATCH,
        queue_capacity: asks.len(),
        max_prefill_rows: s.max_prefill_rows,
        precapture: if s.graphs { Precapture::Default } else { Precapture::None },
        head: s.head.clone(),
        dual_stream: s.dual_stream,
        ..Default::default()
    };
    let host = (!s.named()).then(|| drafters(asks));
    let watched = Watched { inner: backend.clone(), watch: watch.clone(), graphs: vec![], capture: None };
    let parts = EngineParts { arch, weights, backend: Box::new(watched), pool: Box::new(pool.clone()) };
    let engine = Engine::open_with_drafter(cfg, parts, host).unwrap();

    // Admission needs the backend: while it is held here, the engine waits with the first request.
    let held = backend.0.lock().unwrap();
    let mut running = vec![];
    for (i, a) in asks.iter().enumerate() {
        let client = engine.submit(a.request.clone()).unwrap();
        match a.leaves {
            Some(n) => {
                watch.lock().unwrap().leaving.insert(seed(a), (n, client));
            }
            None => running.push((i, client)),
        }
    }
    drop(held);
    let mut events = vec![vec![]; asks.len()];
    for (i, client) in running {
        events[i] = client.collect_blocking();
        match events[i].last() {
            Some(Event::Finished { .. }) => {}
            Some(Event::Failed(e)) => return Err(format!("request {i}: {e}")),
            _ => return Err(format!("request {i}: the engine is gone")),
        }
    }
    engine.drain(Duration::from_secs(60)).map_err(|e| e.to_string())?;
    if engine.health() == Health::Failed {
        return Err("the engine failed after the last client had left".into());
    }

    let mut w = watch.lock().unwrap();
    // A last step of several tokens may have ended a request before its client left.
    let stayed: Vec<_> = w.leaving.drain().map(|(q, (_, client))| (q, client.collect_blocking())).collect();
    w.gone.extend(stayed);
    for (i, a) in asks.iter().enumerate().filter(|(_, a)| a.leaves.is_some()) {
        events[i] = w.gone.remove(&seed(a)).expect("a client that left, or stayed");
    }
    let slots = (0..s.slots).map(|slot| {
        let request = w.last.get(&slot).map(|q| asks.iter().position(|a| seed(a) == *q).unwrap());
        let (history, checkpoints) = (pool.history(slot), pool.checkpoints(slot));
        let (rows, kv, gdp, ring) = match request {
            Some(i) => {
                let last = w.steps[&seed(&asks[i])].last().unwrap();
                let end = match (history.len(), asks[i].leaves) {
                    // Its pages went with it.
                    (0, _) if s.kv_pool.is_some() => 0,
                    // The token emitted last is no input.
                    (0, None) => asks[i].request.prompt.len() + emitted_tokens(&events[i]).len() - 1,
                    (0, Some(_)) => last.position as usize,
                    (n, _) => n,
                };
                (end, w.kv(&backend, slot, layers(&asks[i]), end), w.after(&backend, &last.ctl), vec![])
            }
            None => {
                let ring = backend.read_bytes(w.views[slot as usize].ring, geom.ring_entries as usize * geom.recurrent_bytes as usize);
                let end = s.max_context as usize;
                (end, w.kv(&backend, slot, geom.kv_layers as usize, end), vec![], ring)
            }
        };
        let state = |dev| digest(&[&backend.read_bytes(dev, geom.recurrent_bytes as usize)]);
        let checkpoints = checkpoints.iter().map(|&(at, _, dev)| (at, state(dev))).collect();
        Left { request, history, rows, kv, gdp, ring, checkpoints }
    });
    let slots: Vec<Left> = slots.collect();
    let steps: Vec<Vec<Step>> = asks.iter().map(|a| w.steps.get(&seed(a)).cloned().unwrap_or_default()).collect();

    let (st, p, t) = (engine.stats(), pool.stats(), engine.telemetry());
    let drafted: usize = steps.iter().flatten().map(|s| s.window.len() - 1).sum();
    let accepted: usize = events.iter().flatten().map(|e| if let Event::Tokens { ids, .. } = e { ids.len() - 1 } else { 0 }).sum();
    let programs = |entries: usize| w.programs.get(&entries).map_or(0, |&n| n as u64);
    let finished = |r| events.iter().filter(|e| finish_reason(e) == Some(r)).count() as u64;
    let mut seen = Seen::from([
        ("replayed programs", st.graph_programs),
        ("rows no entry verifies", w.padding as u64),
        ("accepted drafts", accepted as u64),
        ("rejected drafts", (drafted.saturating_sub(accepted)) as u64),
        ("steps the host sampled", st.host_sampler_steps),
        ("programs of both samplers' requests", w.shared as u64),
        ("screens that overflowed", t.head_fallbacks(HeadFallback::Overflow)),
        ("audits that disagreed", t.head_fallbacks(HeadFallback::Audit)),
        ("prefixes forked", p.forks),
        ("prefixes resumed in place", p.in_place),
        ("checkpoints evicted", p.checkpoints_evicted),
        ("requests that met a stop token", finished(FinishReason::Stop)),
        ("clients gone", st.cancelled),
    ]);
    if s.kv_pool.is_some() {
        assert_eq!((p.pages.reserved, p.pages.idle), (0, p.pages.total - p.pages.free), "nobody runs, and every page is free or somebody's: {:?}", p.pages);
        assert_eq!(st.ended_for_pages, 0, "a request has room for all of its context before it starts");
        return Ok(Run { events, steps, slots, seen: of_the_pool(&p, st.waited_for_pages), full: programs(w.full) });
    }
    let full = programs(w.full);
    if s.named() {
        let kinds = [
            (Kind::Drafting, "drafting programs over every slot"),
            (Kind::Host, "host-sampled programs over every slot"),
            (Kind::Plain, "one-row programs over every slot"),
        ];
        seen.extend(kinds.map(|(kind, what)| (what, if s.kind == kind { full } else { 0 })));
        seen.insert("slots filled to the end", slots.iter().filter(|l| l.history.len() == s.max_context as usize).count() as u64);
        seen.insert("slots nobody used", slots.iter().filter(|l| l.request.is_none()).count() as u64);
        if w.full > 8 {
            // As on the device, whose programs take eight.
            seen.insert("programs over half of the slots", if s.step_batch == 8 { programs(8) } else { 0 });
        }
    } else {
        let windows = |i: usize| steps[i].iter().skip(1).map(|s| s.window.len()).collect::<std::collections::BTreeSet<_>>();
        // Requests of any length: all of them seldom decode at once.
        let wide: u64 = (w.full.min(8) / 2 + 1..=w.full).map(programs).sum();
        seen.extend([
            ("drafting programs over most slots, or over five", if s.kind == Kind::Drafting { wide } else { 0 }),
            ("host-sampled programs over most slots, or over five", if s.kind == Kind::Host { wide } else { 0 }),
            ("requests with windows of several lengths", (0..asks.len()).filter(|&i| windows(i).len() > 1).count() as u64),
            ("windows of eight rows", steps.iter().flatten().filter(|s| s.window.len() == 8).count() as u64),
            ("host drafts kept", st.host_accepted),
            ("host drafts refused", st.host_drafted - st.host_accepted),
            ("forced drafts kept", st.forced_accepted),
            ("forced drafts refused", st.forced_drafted - st.forced_accepted),
            ("tokens drawn again", st.redrawn),
            ("drafts made behind a step", st.mtp_on_demand),
            ("drafts of the hybrid drafter kept", if shipped(asks) { st.host_accepted } else { 0 }),
            ("drafts it had made behind a step", if shipped(asks) { st.mtp_on_demand } else { 0 }),
            ("drafts from a prediction kept", st.predicted_accepted),
            ("first steps of several tokens", events.iter().filter(|e| matches!(e.get(1), Some(Event::Tokens { ids, .. }) if ids.len() > 1)).count() as u64),
        ]);
        // The slots were empty: what one of the first requests found there was read by one beside it.
        let shared = |e: &Vec<Event>| matches!(e.first(), Some(Event::Started { cached_tokens: 192.., .. }));
        seen.insert("documents read by another request", events.iter().take(s.slots as usize).filter(|e| shared(e)).count() as u64);
    }
    Ok(Run { events, steps, slots, seen, full })
}

/// What a run with a shared pool is for.
fn of_the_pool(p: &PoolStats, waited: u64) -> Seen {
    Seen::from([
        ("prefixes forked", p.forks),
        ("prefixes resumed in place", p.in_place),
        ("pages copied", p.pages.copies),
        ("conversations given up for their pages", p.pages.evicted),
        ("conversations kept without a slot", p.pages.published as u64),
        ("requests that waited for pages", waited),
    ])
}

/// A request alone: at K = 0, which tells what it emits; and with its drafts, if it has any.
struct Alone {
    plain: Run,
    drafting: Option<Run>,
}

/// What every position of a conversation has, however its tokens fell into steps.
struct Conversation<'a> {
    /// The prompt, and what was emitted behind it. The last token is never an input.
    tokens: Vec<TokenId>,
    /// The parts of [`Step::state`] before the last, with the bytes of a position in each.
    kv: Vec<(&'a [u8], usize)>,
    /// The GDP state before a position, as far as a run alone had it.
    gdp: HashMap<Position, u64>,
    /// What the trunk and the head make of the token at a position.
    readout: HashMap<Position, u64>,
    /// The drafts behind the token at a position, by their place, where a run alone made them.
    drafts: HashMap<(Position, usize), (TokenId, u64)>,
}

impl<'a> Conversation<'a> {
    /// By a request alone, and with drafts, which has the drafter's part.
    fn of(a: &Ask, alone: &'a Run, drafting: Option<&'a Run>) -> Conversation<'a> {
        let (left, drafter) = (&alone.slots[0], drafting.map(|d| &d.slots[0]));
        let part = |l: &'a Left, i: usize| (&l.kv[i][..], l.kv[i].len() / l.rows.max(1));
        let trunk = left.kv.len();
        let mut c = Conversation {
            tokens: [&a.request.prompt[..], &emitted_tokens(&alone.events[0])].concat(),
            kv: (0..trunk).map(|i| part(left, i)).chain(drafter.into_iter().flat_map(|l| (trunk..l.kv.len()).map(move |i| part(l, i)))).collect(),
            gdp: left.checkpoints.iter().copied().collect(),
            readout: HashMap::new(),
            drafts: HashMap::new(),
        };
        for s in &alone.steps[0] {
            c.gdp.insert(s.position, *s.state.last().unwrap());
            for (r, at) in (s.position..).take(c.right(s)).enumerate() {
                c.gdp.insert(at + 1, s.after[r]);
                c.readout.insert(at, s.readout[r]);
            }
        }
        for s in drafting.iter().flat_map(|d| &d.steps[0]) {
            c.drafts.extend(s.drafts.iter().enumerate().map(|(d, draft)| ((s.next, d), *draft)));
        }
        c
    }

    /// The rows of a step before the first with a token that is not the conversation's. What the others
    /// have is nobody's.
    fn right(&self, s: &Step) -> usize {
        let fed = self.tokens[..self.tokens.len() - 1].get(s.position as usize..).unwrap_or_default();
        s.window.iter().zip(fed).take_while(|(w, t)| w == t).count()
    }

    /// The first thing a step has that its position did not have alone.
    fn difference(&self, s: &Step) -> Option<String> {
        let (at, right) = (s.position, self.right(s));
        if right == 0 {
            return Some(format!("the token {} at position {at}, alone {:?}", s.window[0], self.tokens.get(at as usize)));
        }
        for (i, (got, (bytes, width))) in s.state.iter().zip(&self.kv).enumerate() {
            if *got != digest(&[&bytes[..at as usize * width]]) {
                return Some(format!("{} before position {at}", part(i, s.state.len())));
            }
        }
        if s.state.last() != self.gdp.get(&at) {
            return Some(format!("the GDP state before position {at}"));
        }
        for (r, p) in (at..).take(right).enumerate() {
            if s.after.get(r) != self.gdp.get(&(p + 1)) {
                return Some(format!("the GDP state after row {r} at position {at}"));
            }
            if s.readout.get(r) != self.readout.get(&p) {
                return Some(format!("the readout of row {r} at position {at}"));
            }
        }
        let differs = |(d, draft): (usize, &(TokenId, u64))| self.drafts.get(&(s.next, d)).is_some_and(|alone| alone != draft);
        let d = s.drafts.iter().enumerate().position(differs)?;
        Some(format!("draft {d} behind position {}", s.next))
    }
}

/// The tokens a client got, with their logprobs.
fn said(ev: &[Event]) -> Vec<String> {
    let each = |e: &Event| match e {
        Event::Tokens { ids, logprobs } => ids.iter().enumerate().map(|(i, t)| format!("{t} {:?}", logprobs.as_ref().map(|l| &l[i]))).collect(),
        _ => vec![],
    };
    ev.iter().flat_map(each).collect()
}

/// The first thing a request of `together` has, or leaves, that it did not alone.
fn compare(s: &Setup, asks: &[Ask], together: &Run, alone: &[Alone]) -> Result<(), String> {
    let mut conversations = vec![];
    for (i, (a, alone)) in asks.iter().zip(alone).enumerate() {
        let own = alone.drafting.as_ref().unwrap_or(&alone.plain);
        // The same steps, or steps of any length.
        let (c, want) =
            if s.named() { (Conversation::of(a, own, None), own) } else { (Conversation::of(a, &alone.plain, alone.drafting.as_ref()), &alone.plain) };
        let (got, steps) = (&together.steps[i], &want.steps[0]);
        let by_step = || got.iter().zip(steps).enumerate().find_map(|(n, (g, w))| Some((n, g.difference(w)?)));
        let by_position = || got.iter().enumerate().find_map(|(n, g)| Some((n, c.difference(g)?)));
        if let Some((n, what)) = if s.named() { by_step() } else { by_position() } {
            return Err(format!("request {i} differs in step {n}: {what}"));
        }
        let ([got_said, want_said, own_said], whole) = ([&together.events[i], &want.events[0], &own.events[0]].map(|e| said(e)), a.leaves.is_none());
        // A client that goes away has had the first of the tokens.
        if !want_said.starts_with(&got_said) || (whole && got_said.len() < want_said.len()) || own_said != want_said {
            return Err(format!("request {i} got {got_said:?}, alone {want_said:?}, and with drafts {own_said:?}"));
        }
        let (got_end, want_end) = (finish_reason(&together.events[i]), finish_reason(&want.events[0]));
        let steps_differ = s.named() && (got.len() > steps.len() || (whole && got.len() < steps.len()));
        if steps_differ || (whole && got_end != want_end) {
            return Err(format!("request {i} ended with {got_end:?} after {} steps, alone with {want_end:?} after {}", got.len(), steps.len()));
        }
        conversations.push(c);
    }
    for (slot, left) in together.slots.iter().enumerate() {
        let Some(i) = left.request else {
            if left.kv.iter().flatten().chain(&left.ring).any(|&b| b != 0) {
                return Err(format!("something was written to slot {slot}, which no request used"));
            }
            continue;
        };
        let (n, c, last) = (left.history.len(), &conversations[i], together.steps[i].last().unwrap());
        let want = &c.tokens[..c.tokens.len() - 1];
        if n > 0 && (!want.starts_with(&left.history) || (asks[i].leaves.is_none() && n < want.len())) {
            return Err(format!("slot {slot} holds {:?}, which is not what request {i} leaves alone", left.history));
        }
        // The rows of what the conversation has here; alone it may have gone on.
        if let Some(p) = (0..left.kv.len()).find(|&p| left.kv[p][..] != c.kv[p].0[..left.rows * c.kv[p].1]) {
            return Err(format!("slot {slot}: {} are not what request {i} leaves alone", part(p, left.kv.len() + 1)));
        }
        if left.gdp != last.after {
            return Err(format!("slot {slot}: the GDP states after position {} are no longer those of request {i}", last.position));
        }
        if let Some((at, _)) = left.checkpoints.iter().find(|(at, d)| c.gdp.get(at).is_some_and(|k| k != d)) {
            return Err(format!("slot {slot}: the checkpoint at {at} is not what request {i} leaves alone"));
        }
    }
    Ok(())
}

/// `f` of every item, four at a time.
fn parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let four = |some: &[T]| -> Vec<R> {
        std::thread::scope(|s| {
            let running: Vec<_> = some.iter().map(|x| s.spawn(|| f(x))).collect();
            running.into_iter().map(|t| t.join().unwrap()).collect()
        })
    };
    items.chunks(4).flat_map(four).collect()
}

fn below(r: &mut Rng, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}

fn pick<T: Clone>(r: &mut Rng, of: &[T]) -> T {
    of[below(r, of.len())].clone()
}

/// `n` tokens, the first of which stands for request `i`: no two requests share a prefix unless
/// one is made to continue the other.
fn tokens(r: &mut Rng, i: usize, n: usize) -> Vec<TokenId> {
    std::iter::once(16 + i as TokenId).chain((1..n).map(|_| 16 + below(r, VOCAB - 16) as TokenId)).collect()
}

/// The text of a form that never ends: labels of three tokens that are certain, each behind five of
/// which some may follow the one before.
fn endless(may: Pair) -> Rule {
    let (form, len) = (form(12, 5, may), 12 * 8);
    Arc::new(move |text| form(&text[text.len() / len * len..]))
}

impl Setup {
    fn draw(slots: u32, case: usize, r: &mut Rng) -> Setup {
        let head = |screen, margin, cap, audit_every| HeadConfig { screen, margin, cap, audit_every, ..Default::default() };
        // The full head; the screen, never audited and now and then; one whose cap many rows
        // overflow; one that often misses, audited in every step.
        let heads = [head(false, 10.0, 512, 0), head(true, 10.0, 512, 0), head(true, 10.0, 512, 3), head(true, 2.0, 90, 0), head(true, 0.0, 512, 1)];
        Setup {
            slots,
            kind: [Kind::Drafting, Kind::Mixed, Kind::Host, Kind::Plain][case % 4],
            // One program for all slots; programs of eight, as on the device; smaller ones.
            step_batch: [16, 8, 16, 16, 8, 5, 1].get(case).copied().unwrap_or_else(|| pick(r, &[16, 16, 8, 5, 3, 1])),
            policy: KPolicy::Fixed,
            window: WindowLimits::V1,
            default_k: 2,
            head: heads[case % heads.len()].clone(),
            dual_stream: pick(r, &[true, false]),
            graphs: pick(r, &[true, true, false]),
            max_prefill_rows: pick(r, &[8192, 100, 64]),
            // Room for every conversation, or an end many of them meet.
            max_context: if case % 8 == 1 { 128 } else { 1024 },
            // Room for hundreds of checkpoints, or for five.
            checkpoint_budget: if case % 3 == 2 { 21 << 10 } else { 1 << 20 },
            blank_padding: case / 4 % 2 == 0,
            kv_pool: None,
        }
    }

    /// The same, but for the windows: the engine picks them.
    fn chosen(slots: u32, case: usize, r: &mut Rng) -> Setup {
        let s = Setup::draw(slots, case, r);
        // At what a row costs on the device; at next to nothing; at so much that few drafts pay.
        let row = |row_ms| CostLine { row_ms, ..Default::default() }.costs().unwrap();
        // Version 1's; the host's of up to seven drafts beside the MTP drafter's of two; as many of either;
        // a host drafter alone.
        let nine = WindowLimits::for_k(7).unwrap();
        let (window, default_k) = [(nine, 2), (WindowLimits::V1, 2), (WindowLimits::for_k(7).unwrap(), 7), (nine, 0)][case % 4];
        Setup {
            kind: [Kind::Drafting, Kind::Mixed, Kind::Host][case % 3],
            step_batch: pick(r, &[16, 16, 8, 5]),
            policy: KPolicy::Priced(pick(r, &[StepCosts::default(), row(0.1), row(0.5), row(6.0)])),
            window,
            default_k,
            // Whether a step falls back to the full head goes by all rows it emits. Here that is no matter:
            // a screen that is not audited keeps every token K14 could draw. The cap many rows overflow.
            head: if case % 5 == 3 { HeadConfig { margin: 6.0, cap: 400, ..s.head } } else { s.head },
            ..s
        }
    }

    /// One program over all slots, each of which drafts.
    fn drafting(slots: u32) -> Setup {
        Setup {
            slots,
            kind: Kind::Drafting,
            step_batch: 16,
            policy: KPolicy::Fixed,
            window: WindowLimits::V1,
            default_k: 2,
            head: HeadConfig::default(),
            dual_stream: true,
            graphs: true,
            max_prefill_rows: 8192,
            max_context: 1024,
            checkpoint_budget: 1 << 20,
            blank_padding: false,
            kv_pool: None,
        }
    }

    /// The same with one pool of pages for all slots: with room for the whole context of each, for more, and for that
    /// of one, of half and of three quarters of them.
    fn pooled(&self, case: usize) -> Setup {
        let each = (self.max_context as u64).next_multiple_of(KvPoolConfig::PAGE);
        let slots = self.slots as u64;
        let of = [slots, slots.div_ceil(2), slots + 2, (slots * 3).div_ceil(4), 1][case % 5];
        Setup { kv_pool: Some(of * each), ..self.clone() }
    }

    /// Whether the requests pick their windows.
    fn named(&self) -> bool {
        self.policy == KPolicy::Fixed
    }

    fn alone(&self) -> Setup {
        Setup { slots: 1, policy: KPolicy::Fixed, kv_pool: None, ..self.clone() }
    }
}

impl Ask {
    /// A request with a prompt of its own.
    fn fresh(s: &Setup, r: &mut Rng, i: usize) -> Ask {
        let (host, drafts) = match s.kind {
            Kind::Drafting => (false, true),
            Kind::Host => (true, true),
            Kind::Plain => (false, false),
            Kind::Mixed => (below(r, 4) == 0, below(r, 3) > 0),
        };
        let warm = |temperature, min_p| SamplingParams { temperature, min_p, ..SamplingParams::greedy() };
        // Logprobs, penalties and temperatures above 1 are the host's.
        let (sampling, logprobs) = match (host, below(r, 4)) {
            (false, 0) => (warm(0.8, 0.05), None),
            (false, 1) => (SamplingParams { top_p: 0.9, top_k: 20, ..warm(1.0, 0.02) }, None),
            (false, _) => (SamplingParams::greedy(), None),
            (true, 0) => (SamplingParams { repetition_penalty: 1.3, frequency_penalty: 0.5, ..warm(1.2, 0.0) }, None),
            (true, 1) => (warm(0.8, 0.05), Some(1)),
            (true, _) => (SamplingParams::greedy(), Some(3)),
        };
        let n = 1 + below(r, (s.max_context as usize - 2).min(130));
        let request = GenerateRequest {
            sampling: SamplingParams { seed: r.next_u64() << 8 | i as u64, ..sampling },
            k: if drafts { pick(r, &[None, None, Some(1), Some(2)]) } else { Some(0) },
            logprobs,
            cache: pick(r, &[CachePolicy::UseAndStore, CachePolicy::UseAndStore, CachePolicy::UseAndStore, CachePolicy::UseOnly, CachePolicy::Bypass]),
            ignore_eos: s.kind != Kind::Mixed || below(r, 2) == 0,
            ..GenerateRequest::greedy(tokens(r, i, n), 4 + below(r, if s.max_context < 1024 { 96 } else { 24 }) as u32)
        };
        let mut a = Ask { request, truth: vec![], right: pick(r, &[0.0, 0.5, 0.9]), plan: PLANS[0], rule: None, leaves: None, stays: 0 };
        if !s.named() {
            // Most leave their K to the engine. Its programs have to come to the length of many steps.
            a.request.k = if drafts { pick(r, &[None, None, None, None, None, Some(1)]) } else { Some(0) };
            a.request.max_new_tokens += 24;
            a.plan = pick(r, &PLANS);
            if below(r, 4) == 0 {
                a.rule = Some(pick(r, &[THIRD, HALF]));
                a.request.ignore_eos = false;
            }
        }
        if below(r, 4) == 0 {
            // It ends at a grid position, and leaves a checkpoint there.
            let fed = a.request.prompt.len() + a.request.max_new_tokens as usize - 1;
            a.request.max_new_tokens += (fed.next_multiple_of(64) - fed) as u32;
        }
        a
    }

    /// A request that goes on from somewhere in what `base` emitted, with tokens of its own.
    fn continuing(s: &Setup, r: &mut Rng, i: usize, base: &Ask) -> Ask {
        let mut a = Ask::fresh(s, r, i);
        // One token of its own at least. It does not go on as `base` does.
        let Some(room) = (s.max_context as usize - 3).checked_sub(base.request.prompt.len()) else { return a };
        let (start, most) = (base.request.prompt.len(), base.truth.len().min(room));
        let kept = match below(r, 3) {
            0 => below(r, most + 1),
            // From a grid position, where there may be a checkpoint: it resumes right where the two part.
            1 => (start + below(r, most + 1)).next_multiple_of(64) - start,
            // From the end of what was fed: which token came next is in no history.
            _ => base.truth.len() - 1,
        };
        let kept = kept.min(most);
        let more = 1 + below(r, 40);
        let mut own = tokens(r, i, more);
        if base.truth.get(kept) == Some(&own[0]) {
            own[0] += 100;
        }
        a.request.prompt = [&base.request.prompt[..], &base.truth[..kept], &own].concat();
        a.request.prompt.truncate(s.max_context as usize - 2);
        a.request.cache = CachePolicy::UseAndStore;
        a
    }

    /// Runs the request alone: at K = 0, for the tokens its drafts are planted from, and as it is.
    fn alone(&mut self, s: &Setup) -> Alone {
        let alone = |a: &Ask| run(&s.alone(), std::slice::from_ref(a), None, true).unwrap_or_else(|e| panic!("alone: {e}\n{a:?}"));
        self.request.constraint = self.rule.map(|may| Box::new(Ruled::new(&endless(may))) as Box<_>);
        let plain = alone(&Ask { request: GenerateRequest { k: Some(0), ..self.request.clone() }, ..self.clone() });
        self.truth = emitted_tokens(&plain.events[0]);
        if let Some(may) = self.rule.filter(|_| self.request.sampling.seed & 256 == 0) {
            // Certain of every token, and wrong about some.
            self.request.constraint = Some(Box::new(Ruled::new(&guessing(&endless(may), &self.truth))));
        }
        let drafting = self.speculates(s).then(|| alone(self));
        Alone { plain, drafting }
    }

    /// Runs the request alone, and has some requests stop at a token they emit, and the clients of
    /// others leave before the end.
    fn settle(&mut self, s: &Setup, r: &mut Rng) -> Alone {
        let mut alone = self.alone(s);
        let some = self.stays + below(r, self.truth.len() - self.stays);
        match below(r, 6) {
            0 if !self.truth[..self.stays].contains(&self.truth[some]) => {
                self.request.stop_token_ids = [self.truth[some]].into_iter().collect();
                alone = self.alone(s);
            }
            1 if some > 0 => self.leaves = Some(some),
            _ => {}
        }
        if !s.named() && below(r, 3) == 0 {
            // It says what it expects to answer, and is right but for one token in 25.
            let expected = self.truth.iter().enumerate().map(|(i, &t)| if i % 25 == 24 { (t + 1) % VOCAB as u32 } else { t });
            self.request.prediction = expected.collect();
        }
        alone
    }
}

/// The setup and the requests of a case, and the run of each request alone.
fn draw(slots: u32, case: usize, named: bool) -> (Setup, Vec<Ask>, Vec<Alone>) {
    let mut r = Rng::new((slots as u64) << 32 | case as u64 | (!named as u64) << 48);
    let s = if named { Setup::draw(slots, case, &mut r) } else { Setup::chosen(slots, case, &mut r) };
    let n = slots as usize;
    // Most cases have more requests than slots, some leave slots idle.
    let (first, more) = if case % 7 == 5 && n > 1 { (n / 2, 0) } else { (n, (n / 2).max(2)) };
    let settle = |asks: Vec<Ask>, r: &mut Rng| -> Vec<(Ask, Alone)> {
        let own: Vec<(Ask, u64)> = asks.into_iter().map(|a| (a, r.next_u64())).collect();
        parallel(&own, |(a, seed)| {
            let mut a = a.clone();
            let alone = a.settle(&s, &mut Rng::new(*seed));
            (a, alone)
        })
    };
    let mut asks: Vec<Ask> = (0..first).map(|i| Ask::fresh(&s, &mut r, i)).collect();
    if s.named() && s.kind != Kind::Mixed {
        // A round reads one prompt at least, and then has a step of up to three tokens for whoever
        // decodes.
        let rounds: usize = asks.iter().map(|a| (a.request.prompt.len() - 1).div_ceil(s.max_prefill_rows as usize)).sum();
        for a in &mut asks {
            a.stays = rounds * if a.speculates(&s) { 3 } else { 1 };
            a.request.max_new_tokens += a.stays as u32;
        }
    }
    if !s.named() && s.max_context == 1024 && case % 2 == 0 {
        // Half of the requests ask about one document, which ends at a grid position or behind one.
        let n = pick(&mut r, &[256, 257, 256 + 63, 300]);
        let document = tokens(&mut r, VOCAB - 17, n);
        for a in asks.iter_mut().step_by(2) {
            a.request.prompt.truncate(40);
            a.request.prompt.splice(0..0, document.iter().copied());
            a.request.cache = CachePolicy::UseAndStore;
        }
    }
    let mut settled = settle(asks, &mut r);
    // They get a slot when a request ends, while the others decode. One that continues what has
    // just ended does so in place, if its checkpoints are kept; what still decodes is forked.
    let mut ends: Vec<usize> = (0..first).collect();
    ends.sort_by_key(|&i| settled[i].0.leaves.unwrap_or(settled[i].0.truth.len()));
    let next = |i: usize, r: &mut Rng| {
        let base = match below(r, 4) {
            0 => return Ask::fresh(&s, r, i),
            1 => below(r, first),
            _ => ends[(i - first) % first],
        };
        Ask::continuing(&s, r, i, &settled[base].0)
    };
    let asks = (first..first + more).map(|i| next(i, &mut r)).collect();
    settled.extend(settle(asks, &mut r));
    if case % 2 == 1 {
        // A hint keeps every conversation, and a request that continues one leaves it in its slot.
        for (i, (a, _)) in settled.iter_mut().enumerate() {
            a.request.retention.ttl = Some(Duration::from_secs(300));
            a.request.fork_parent = i >= first;
        }
    }
    let (asks, alone) = settled.into_iter().unzip();
    (s, asks, alone)
}

/// Draws and runs `cases` cases with `slots` slots, whose windows the requests name or the engine picks.
fn hold(slots: u32, cases: usize, named: bool) {
    let times: usize = std::env::var("SPARKPLUG_ISOLATION_CASES").map_or(1, |n| n.parse().expect("a number of times"));
    let [mut seen, mut pooled] = [Seen::new(), Seen::new()];
    for case in 0..cases * times {
        let (s, asks, alone) = draw(slots, case, named);
        for (s, seen) in [(s.pooled(case), &mut pooled), (s, &mut seen)] {
            let ran = run(&s, &asks, None, true).and_then(|r| compare(&s, &asks, &r, &alone).map(|()| r.seen));
            let ran = ran.unwrap_or_else(|e| panic!("{slots} slots, case {case}: {e}\n{s:?}"));
            ran.into_iter().for_each(|(what, n)| *seen.entry(what).or_default() += n);
        }
    }
    println!("{slots} slots: {seen:?}\nwith one pool: {pooled:?}");
    // A lone slot has no neighbour that pads its windows, forks from it or reads for it, and its few requests leave
    // room for their checkpoints.
    let of_others = [
        "rows no entry verifies",
        "programs of both samplers' requests",
        "prefixes forked",
        "documents read by another request",
        "checkpoints evicted",
        "pages copied",
        "requests that waited for pages",
    ];
    let missing: Vec<_> = seen.iter().filter(|(what, n)| **n == 0 && (slots > 1 || !of_others.contains(what))).collect();
    assert!(missing.is_empty(), "{slots} slots: the cases have no {missing:?}");
    let missing: Vec<_> = pooled.iter().filter(|(what, n)| **n == 0 && (slots > 1 || !of_others.contains(what))).collect();
    assert!(missing.is_empty(), "{slots} slots with one pool: the cases have no {missing:?}");
}

/// ISO-1: four slots.
#[test]
fn iso1_four_slots() {
    hold(4, 20, true);
}

/// ISO-2: eight slots.
#[test]
fn iso2_eight_slots() {
    hold(8, 10, true);
}

/// ISO-3: sixteen slots.
#[test]
fn iso3_sixteen_slots() {
    hold(16, 6, true);
}

/// A case for faults to show in: a request for each slot, all in one program for a while, and still
/// at it for a while after a fault. Each is run alone, and together without a fault.
struct Telling {
    setup: Setup,
    asks: Vec<Ask>,
    alone: Vec<Alone>,
}

impl Telling {
    fn new(setup: Setup, sampling: SamplingParams) -> Telling {
        let slots = setup.slots;
        let mut r = Rng::new(slots as u64);
        let ask = |i: usize| {
            let request = GenerateRequest {
                sampling: SamplingParams { seed: i as u64, ..sampling.clone() },
                ignore_eos: true,
                ..GenerateRequest::greedy(tokens(&mut r, i, 40 + 7 * i), 4 * (slots - i as u32) + 24)
            };
            Ask { request, truth: vec![], right: 0.5, plan: PLANS[i % PLANS.len()], rule: None, leaves: None, stays: 0 }
        };
        let asks: Vec<Ask> = (0..slots as usize).map(ask).collect();
        let settled = parallel(&asks, |a| {
            let mut a = a.clone();
            let alone = a.alone(&setup);
            (a, alone)
        });
        let (asks, alone) = settled.into_iter().unzip();
        let t = Telling { setup, asks, alone };
        assert_eq!(t.with(None, true), Ok(()));
        t
    }

    fn with(&self, fault: Option<Fault>, guarded: bool) -> Result<(), String> {
        let r = run(&self.setup, &self.asks, fault, guarded)?;
        assert!(r.full > FAULTY as u64);
        compare(&self.setup, &self.asks, &r, &self.alone)
    }
}

/// ISO-4: one launch of one program finds an entry's slot in the record of another: what a wrong
/// offset into the records does. The reference refuses it, whichever launch it is. Without the guard the
/// engine goes on, and the comparison with the run alone finds it.
#[test]
fn iso4_a_launch_with_another_slots_record_is_found() {
    for slots in [4, 16] {
        let t = Telling::new(Setup::drafting(slots), SamplingParams::greedy());
        let mut r = Rng::new(slots as u64);
        // The trunk's K09, K11 (append and top-k) and K12, and the K11s and K12 of either draft.
        let entries = slots.min(MAX_STEP_BATCH) as usize;
        let faults: Vec<Fault> =
            (0..10).map(|launch| Fault::Record { launch, entry: below(&mut r, entries), by: 1 + below(&mut r, slots as usize - 1) as u32 }).collect();
        let found = parallel(&faults, |&f| [true, false].map(|guarded| t.with(Some(f), guarded)));
        for (fault, [guarded, unguarded]) in faults.iter().zip(found) {
            assert!(guarded.as_ref().is_err_and(|e| e.contains("the slot record the state of slot")), "{slots} slots, {fault:?}: {guarded:?}");
            assert!(unguarded.as_ref().is_err_and(|e| e.contains("differs in step")), "{slots} slots, {fault:?}, unguarded: {unguarded:?}");
        }
        // There is no eleventh.
        assert_eq!(t.with(Some(Fault::Record { launch: 10, entry: 0, by: 1 }), true), Ok(()));

        // Slots that share a pool are told apart by their page tables, where the arrays are everybody's.
        let t = Telling { setup: t.setup.pooled(0), ..t };
        assert_eq!(t.with(None, true), Ok(()));
        for (fault, found) in faults.iter().zip(parallel(&faults, |&f| t.with(Some(f), true))) {
            assert!(found.as_ref().is_err_and(|e| e.contains("the slot record the state of slot")), "{slots} slots with one pool, {fault:?}: {found:?}");
        }
    }
}

/// Faults that no control block contradicts: two entries that run in each other's place with block and
/// record, and a prefill pass that finds the record of a decoding slot — a prefill does not say which
/// slot it is for.
fn quiet_faults(slots: u32) -> [Fault; 4] {
    let (last, entry) = (slots as usize - 1, slots.min(MAX_STEP_BATCH) as usize - 1);
    [Fault::Places(0, 1), Fault::Places(entry / 2, entry), Fault::Prefill { source: last as SlotId, slot: 0 }, Fault::Prefill { source: 2, slot: 1 }]
}

/// ISO-5: what the guard cannot see, the comparison finds.
#[test]
fn iso5_faults_without_a_contradiction_are_found() {
    for slots in [4, 8, 16] {
        let t = Telling::new(Setup::drafting(slots), SamplingParams::greedy());
        let faults = quiet_faults(slots);
        for (fault, found) in faults.iter().zip(parallel(&faults, |&f| t.with(Some(f), true))) {
            assert!(found.as_ref().is_err_and(|e| e.contains("differs in step")), "{slots} slots, {fault:?}: {found:?}");
        }
    }
}

/// ISO-6: a neighbour's drafts do not decide which head serves an entry. Every row that counts keeps
/// exactly as many candidates as the cap allows, while the entry's other rows keep more and set the
/// entry's one overflow flag. The 16 candidates of a margin of 0 are far too few for these requests:
/// what the screen draws is hardly ever what the full head does.
#[test]
fn iso6_the_padding_rows_do_not_choose_the_head() {
    for slots in [4, 8, 16] {
        let setup = Setup { head: HeadConfig { margin: 0.0, cap: 16, ..Default::default() }, blank_padding: true, ..Setup::drafting(slots) };
        let t = Telling::new(setup, SamplingParams { temperature: 1.0, min_p: 0.01, ..SamplingParams::greedy() });
        let padding = run(&t.setup, &t.asks, None, true).unwrap().seen["rows no entry verifies"];
        assert!(padding > 0, "{slots} slots: every row was an entry's own");
    }
}

/// ISO-7: four slots, whose windows the engine picks, with a host drafter for each.
#[test]
fn iso7_four_slots_and_the_engines_windows() {
    hold(4, 24, false);
}

/// ISO-8: eight.
#[test]
fn iso8_eight_slots_and_the_engines_windows() {
    hold(8, 12, false);
}

/// ISO-9: sixteen.
#[test]
fn iso9_sixteen_slots_and_the_engines_windows() {
    hold(16, 8, false);
}

/// ISO-11: one, which its requests have one after the other.
#[test]
fn iso11_one_slot_and_the_engines_windows() {
    hold(1, 24, false);
}

/// ISO-10: without the guard, a comparison by position finds the faults of ISO-4 and ISO-5 too. A step whose windows the
/// host wrote makes no drafts, so of the launches only the trunk's are there in every program.
#[test]
fn iso10_faults_are_found_whoever_picks_the_windows() {
    for slots in [4, 8, 16] {
        // Rows that cost little: one program over all slots, with windows for whoever has drafts.
        let policy = KPolicy::Priced(CostLine { row_ms: 0.1, ..Default::default() }.costs().unwrap());
        let t = Telling::new(Setup { policy, ..Setup::drafting(slots) }, SamplingParams::greedy());
        let record = |launch| Fault::Record { launch, entry: launch, by: 1 + launch as u32 % (slots - 1) };
        let faults = [&[0, 1, 2, 3].map(record)[..], &quiet_faults(slots)].concat();
        for (fault, found) in faults.iter().zip(parallel(&faults, |&f| t.with(Some(f), false))) {
            // The host drafter knows what its request emits, and stops the engine at another token.
            assert!(found.is_err(), "{slots} slots, {fault:?}");
        }
    }
}

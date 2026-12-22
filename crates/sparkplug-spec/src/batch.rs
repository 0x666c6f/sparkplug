//! One step for all streams of a batch (docs/V2_SPEC_TREE.md §7.6): the drafts each of them
//! verifies, and the programs they share.
//!
//! A program reads the trunk's weights once for all of its rows, so in a batch it is rows that
//! streams compete for. A draft that pays for a stream alone, whose step takes 14 ms before the first
//! one, need not pay in a step that seven others share. The [`Coordinator`] asks the drafter of every
//! stream ([`DrafterPool`]) what there is to go on with, and picks the windows and the programs of
//! the step from all of it.
//!
//! **What it picks from.** For every stream, the tokens a window of up to `k` drafts is expected to
//! emit: those of the best of its chains — behind its longest match, in a copy that broke, or its
//! MTP drafts — cut at `k`. As far as a copy says what the MTP drafts say, the surer of the two is
//! right about it. Under [`Packing::Uniform`], how step programs are built today, all windows of a
//! program are as deep as its deepest. A row of padding costs what any other does, so a stream
//! verifies whatever it has for it, and streams that go deep are put into a program with their like
//! where that is worth another pass over the weights. Under [`Packing::Ragged`] every stream has the
//! rows it asks for and no others.
//!
//! **What it goes for.** The time that all streams take together, and not the most tokens per ms in
//! this step. A copy has only so many tokens to give, and they come cheap in any step: hurrying
//! through them is worth little. So a stream's tokens are measured by the time they take it at its
//! best — the least ms per token of a batch of streams like it — and the plan is the one that gets
//! the most of such work done per ms.
//!
//! **How.** For work worth `w` and a step of `t` ms the plan that is best in `w − r × t` is found
//! exactly (over the streams in the order of what depth is worth to them); then `r` is the `w ÷ t` of
//! that plan, and so on until it no longer grows, which is the most there is. It takes a few rounds.
//! Behind the windows of a program the MTP drafter makes as many drafts as its streams are likely to
//! need: one whose copy goes on needs none.
//!
//! **The rule without the search.** An engine that builds its programs itself, and asks for nothing but
//! how many drafts their windows hold, has the answer in [`BatchCosts::depth`]: a row runs where it is
//! accepted more often than it costs (§7.7). [`Depth::Priced`] has the coordinator go by it.
//!
//! **What it cannot do.** A window decides how many tokens a step emits and never which (§5.1). Every
//! stream runs in every step, with one row at least, so none waits for another.
//!
//! Nothing is allocated after construction (`tests/no_alloc.rs`).
use std::ops::Range;

use crate::hybrid::{mtp_chain, MtpDrafts, StepCosts};
use crate::offer::{Chain, Source, MAX_CHAINS, MAX_WINDOW_DRAFTS};
use crate::pool::{DrafterPool, Lease};
use crate::projection::{Drafter, Head, StepModel, Window};
use crate::{SpecError, TokenId};

/// Entries a program can have: what the reference backend runs. The device's kernels take 8.
pub const MAX_ENTRIES: usize = 16;
const WINDOW_ROWS: usize = MAX_WINDOW_DRAFTS + 1;
const MAX_PROGRAM_ROWS: usize = MAX_ENTRIES * WINDOW_ROWS;

/// Routed experts one row of the MTP block reads, and their size: CUDA_KERNELS.md, K08.
const MTP_EXPERTS: f64 = 10.0;
const MTP_EXPERT_MB: f64 = 3.342_336;

/// The time of every uniform program, in ms: by its entries, then the rows of their windows, each from 1
/// on, then what the MTP drafter does behind it: nothing, only its KV rows, or 1 to 7 drafts.
pub type ProgramTimes = [[[f64; MAX_WINDOW_DRAFTS + 2]; WINDOW_ROWS]; MAX_ENTRIES];

/// What a step program costs, in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchCosts {
    /// `Some`: uniform programs take these times, whatever the rest says.
    pub times: Option<&'static ProgramTimes>,
    /// `rows_ms[r]`: a program over `r` rows, whichever streams they are of.
    pub rows_ms: [f64; MAX_PROGRAM_ROWS + 1],
    /// Of every entry besides its rows: the GDP state and the index keys it reads once.
    pub entry_ms: f64,
    /// Of a program with more than one entry, once: a lone slot can have a faster step of its own.
    pub batch_ms: f64,
    /// `draft_ms[e]`: one MTP draft for each of `e` entries. Keeping the MTP block's KV rows without
    /// drafting is charged the same, its upper bound.
    pub draft_ms: [f64; MAX_ENTRIES + 1],
    /// Of one more routed expert in every block, which programs of as many rows need not have: what a
    /// window that branches saves or adds ([`crate::census`]). Nothing else counts with it.
    pub expert_ms: f64,
}

impl BatchCosts {
    /// Rows that one launch of the device's batch kernels serves (`k03_batch.cu`): more take another
    /// pass over the weights.
    pub const ROWS_PER_LAUNCH: f64 = 24.0;

    /// The times of `model` `[ESTIMATE]`: its step, with rows of other streams for the rows of one.
    /// They share the trunk's weights, and routed experts as far as the occupancy model has them meet.
    pub fn of(model: &StepModel, head: Head) -> Self {
        let model = StepModel { rows_per_launch: Self::ROWS_PER_LAUNCH, ..*model };
        let gather_mb = model.shape.kv_gather_rows * model.shape.kv_row_bytes / 1e6;
        let scan_mb = model.context_tokens * model.shape.index_key_bytes / 1e6;
        let entry_mb = model.shape.gdp_state_mb + model.shape.dsa_mixers * scan_mb;
        let rows_ms = |rows: usize| {
            if rows == 0 {
                return 0.0;
            }
            // The step counts what an entry reads once: the state for the window, the keys for every pass.
            let w = Window::chain(rows - 1);
            let once_mb = model.shape.gdp_state_mb + model.passes(&w) * model.shape.dsa_mixers * scan_mb;
            model.step_ms(&w, Drafter::None, head) - once_mb / model.bandwidth_gb_s
        };
        let draft_ms = |entries: usize| {
            let experts = model.shape.expert_pool * (1.0 - (1.0 - MTP_EXPERTS / model.shape.expert_pool).powi(entries as i32));
            let own_mb = entries as f64 * (model.shape.mtp_step_gathers * gather_mb + scan_mb);
            let mb = model.shape.mtp_step_mb + (experts - MTP_EXPERTS) * MTP_EXPERT_MB + own_mb;
            mb / model.bandwidth_gb_s + model.shape.mtp_step_launches * model.launch_ms
        };
        BatchCosts {
            times: None,
            rows_ms: std::array::from_fn(rows_ms),
            entry_ms: entry_mb / model.bandwidth_gb_s,
            batch_ms: 0.0,
            draft_ms: std::array::from_fn(|e| if e == 0 { 0.0 } else { draft_ms(e) }),
            expert_ms: 1.0 / model.experts_per_token(1.0, 1.0),
        }
    }

    /// A line through what the device was seen to do `[ESTIMATE]`: `pass_ms` for every pass over the
    /// weights and `row_ms` for every row, the rest as in [`of`](Self::of).
    pub fn line(pass_ms: f64, row_ms: f64) -> Self {
        let passes = |rows: usize| (rows as f64 / Self::ROWS_PER_LAUNCH).ceil();
        BatchCosts { rows_ms: std::array::from_fn(|r| passes(r) * pass_ms + r as f64 * row_ms), ..Self::of(&StepModel::REFERENCE, Head::Screen) }
    }

    /// The batch fit: the device as main has it at 4546809 `[ESTIMATE]`. A line through the steps it
    /// timed there, of 2 to 8 streams at K = 0, 1 and 2 (ADR-003), which misses none by more than 4 %.
    /// The step of a lone slot, 18.45 ms at K = 2 (ITL p50, b809f2a), is faster than such a line has
    /// it, so a program of several streams takes 2.1 ms more than its rows and entries.
    ///
    /// An expert is what K06 takes for it, in 28 blocks. Its two launches take 99.1 and 98.3 µs for 24
    /// routes over 24 experts, and 52.7 and 59.0 for 24 over 12 `[MEASURED]` (main at 617613d).
    pub fn device() -> Self {
        let expert_ms = 28.0 * ((0.0991 + 0.0983) - (0.0527 + 0.0590)) / 12.0;
        BatchCosts { batch_ms: 2.1, expert_ms, ..Self::line(11.4, 1.74) }
    }

    /// The line of [`StepCosts::measured`] for any number of streams: whole steps, 12.75 ms for a pass
    /// over the weights and 1.913 ms for a row, whatever stream it is of and whatever the MTP block does.
    /// It is within 3 % of the steps of 1, 4 and 8 streams it was fitted to, and up to 9 % short of those
    /// of 2, 3, 5 and 6: [`device`](Self::device) is the better one for a batch, and this one shows what
    /// hangs on the choice.
    ///
    /// An expert is what whole steps show at the least. Eight streams with one draft each took 45.55 ms
    /// with a text of their own and 40.02 when they were at two places of one text `[MEASURED]` (main at
    /// 617613d): 4 different rows for 16.
    pub fn measured() -> Self {
        let (line, model) = (Self::line(12.75, 1.913), &StepModel::REFERENCE);
        let expert_ms = (45.55 - 40.02) / (model.distinct_experts(16.0) - model.distinct_experts(4.0));
        BatchCosts { entry_ms: 0.0, draft_ms: [0.0; MAX_ENTRIES + 1], expert_ms, ..line }
    }

    /// What a step costs a stream that is alone in it. The passes of the MTP block are apart here, where
    /// [`StepCosts::measured`] has them in its line.
    pub fn alone(&self) -> StepCosts {
        let window_ms = std::array::from_fn(|k| self.program_ms(k + 1, 1, None));
        let draft_ms = self.draft_ms[1];
        StepCosts { window_ms, draft_ms, track_ms: draft_ms, behind_ms: draft_ms, ..StepCosts::of(&StepModel::REFERENCE, Head::Screen) }
    }

    /// A program of `rows` rows over `entries` streams. `mtp`: the drafts the MTP drafter makes behind
    /// it for each of them, `None` where it does not run.
    pub fn program_ms(&self, rows: usize, entries: usize, mtp: Option<usize>) -> f64 {
        if let Some(times) = self.times.filter(|_| entries > 0 && rows % entries == 0) {
            return times[entries - 1][rows / entries - 1][mtp.map_or(0, |drafts| 1 + drafts)];
        }
        let shared = if entries > 1 { self.batch_ms } else { 0.0 };
        self.rows_ms[rows] + shared + entries as f64 * self.entry_ms + mtp.map_or(0.0, |drafts| drafts.max(1) as f64 * self.draft_ms[entries])
    }

    /// What the `k`-th draft of the windows of a program has to be accepted with, on average over its
    /// `entries` streams, for the row it takes in each of them to pay: the tokens that could be had in the
    /// time of such a row, where a ms is worth `rate` of them.
    pub fn row_price(&self, entries: usize, k: usize, rate: f64) -> f64 {
        rate * (self.program_ms(entries * (1 + k), entries, None) - self.program_ms(entries * k, entries, None)) / entries as f64
    }

    /// How many drafts the windows of a program of `entries` streams hold, `most` at most, where a ms is
    /// worth `rate` tokens. `held(k)` is how many of the `k`-th drafts of its streams are expected to be
    /// accepted: the sum of their path probabilities, to which a stream without such a draft adds nothing
    /// and for which it runs a row all the same.
    ///
    /// The rows it takes pay together and the last of every window by itself, and none behind them would.
    pub fn depth(&self, entries: usize, most: usize, rate: f64, held: impl Fn(usize) -> f64) -> usize {
        let (mut best, mut worth, mut depth) = (0.0, 0.0, 0);
        for k in 1..=most {
            worth += held(k) - entries as f64 * self.row_price(entries, k, rate);
            if worth > best {
                (best, depth) = (worth, k);
            }
        }
        depth
    }

    /// The best `entries` streams do with the MTP drafter alone: the drafts it makes for each in every
    /// step, `most` at most, and the tokens per ms they emit. The second is what a ms is worth to them,
    /// the `rate` of [`depth`](Self::depth). `held` is as there, of its drafts.
    pub fn mtp_cycle(&self, entries: usize, most: usize, held: impl Fn(usize) -> f64) -> (usize, f64) {
        let mut tokens = entries as f64;
        let mut best = (0, tokens / self.program_ms(entries, entries, Some(0)));
        for k in 1..=most {
            tokens += held(k);
            let rate = tokens / self.program_ms(entries * (1 + k), entries, Some(k));
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best
    }

    fn validate(&self) -> Result<(), SpecError> {
        if !self.rows_ms[1..].iter().all(|ms| ms.is_finite() && *ms > 0.0) {
            return Err(SpecError::Config("a positive time for every program"));
        }
        if [self.entry_ms, self.batch_ms, self.expert_ms].iter().chain(&self.draft_ms).any(|ms| !ms.is_finite() || *ms < 0.0) {
            return Err(SpecError::Config("no negative time for an entry, a batch, an MTP draft or an expert"));
        }
        Ok(())
    }
}

/// What the windows of a program have in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Packing {
    /// Their depth: a program of `e` entries has `e × (1 + k)` rows. It is what `BatchPlan` on main says.
    #[default]
    Uniform,
    /// Nothing: a program has the rows its windows add up to. For a backend whose kernels find a row's
    /// entry in a table.
    Ragged,
}

/// Who says how many drafts the windows of a program hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Depth {
    /// The search, which picks the programs too.
    #[default]
    Searched,
    /// Its rows: the streams share programs in the order of the asks, as many as fit, and each program is
    /// as deep as pays ([`BatchCosts::depth`]) at what a ms is worth to its streams with the MTP drafter
    /// alone. What an engine gets that decides on nothing but K.
    Priced,
    /// Nobody: every window has all the drafts there are for it, whatever they are worth. To compare with.
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchConfig {
    /// The most streams of a step.
    pub streams: usize,
    pub packing: Packing,
    /// Unless it is searched for, windows are packed [`Packing::Uniform`].
    pub depth: Depth,
    /// A program whose windows are all copies makes no MTP drafts. Who needs some behind it gets them from
    /// a program of their own ([`Coordinator::behind`]).
    pub on_demand: bool,
    /// Entries of a program, 1 to [`MAX_ENTRIES`]: the backend's `step_entries`.
    pub max_entries: usize,
    /// Rows of a program, one window's at least: `SPK_STEP_ROWS` of the device's kernels.
    pub max_rows: usize,
    /// Rows of one window, 1 to 8: the backend's `max_window_rows`.
    pub max_window_rows: usize,
    pub costs: BatchCosts,
}

impl BatchConfig {
    /// Uniform programs of up to 8 entries and 24 rows, what the device takes on main, with windows of
    /// up to 8 rows, at what main has timed ([`BatchCosts::device`]).
    pub fn new(streams: usize) -> Self {
        let max_rows = BatchCosts::ROWS_PER_LAUNCH as usize;
        BatchConfig {
            streams,
            packing: Packing::Uniform,
            depth: Depth::Searched,
            on_demand: false,
            max_entries: 8,
            max_rows,
            max_window_rows: WINDOW_ROWS,
            costs: BatchCosts::device(),
        }
    }

    /// The most entries of a program whose windows hold `k` drafts each.
    pub fn entries(&self, k: usize) -> usize {
        self.max_entries.min(self.max_rows / (1 + k))
    }
}

/// A stream that is ready for its next step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ask<'a> {
    /// Its drafter; `None` when it has none, and only its MTP drafts to verify.
    pub lease: Option<Lease>,
    /// Streams of different classes never share a program (`StepClass` on main).
    pub class: u32,
    /// The most drafts it can verify: one less than the tokens it may still emit. Where a slot has no
    /// room for the rows of a window it is 0 for every stream of the class.
    pub room: usize,
    /// `None` when it runs without the MTP drafter. It shares no program with one that runs with it.
    pub mtp: Option<MtpDrafts<'a>>,
}

/// A stream's part in a program.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    /// Which of the asks it is.
    pub ask: usize,
    /// The drafts it verifies, `window.drafts` of them. Those of [`Source::Mtp`] are the ones the
    /// device made; any others are the host's to write.
    pub window: Chain,
}

impl Entry {
    /// Whether its drafts are copied from its own text.
    pub fn copies(&self) -> bool {
        self.window.drafts > 0 && self.window.source != Source::Mtp
    }
}

/// A step program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub class: u32,
    /// Drafts of its deepest window. Under [`Packing::Uniform`] every window has `1 + k` rows.
    pub k: usize,
    /// Rows, padding included.
    pub rows: usize,
    /// Drafts the MTP drafter makes behind it for each entry: 0 when it only keeps its KV rows, and
    /// `None` when it does not run.
    pub mtp: Option<usize>,
    entries: Range<usize>,
}

/// The programs of one step. One plan serves all steps of a batch.
#[derive(Debug, Clone, Default)]
pub struct Plan {
    programs: Vec<Program>,
    entries: Vec<Entry>,
}

impl Plan {
    /// For up to `streams` streams.
    pub fn new(streams: usize) -> Self {
        Plan { programs: Vec::with_capacity(streams), entries: Vec::with_capacity(streams) }
    }

    pub fn clear(&mut self) {
        self.programs.clear();
        self.entries.clear();
    }

    pub fn programs(&self) -> &[Program] {
        &self.programs
    }

    /// The entries of one of its programs; those of a program the coordinator made are in the order of
    /// the asks.
    pub fn entries(&self, of: &Program) -> &[Entry] {
        &self.entries[of.entries.clone()]
    }

    /// Adds a program of `entries`, with the rows that `packing` gives it.
    pub fn push(&mut self, class: u32, packing: Packing, mtp: Option<usize>, entries: impl IntoIterator<Item = Entry>) {
        let from = self.entries.len();
        self.entries.extend(entries);
        let of = &self.entries[from..];
        let k = of.iter().map(|e| e.window.drafts).max().unwrap_or(0);
        let rows = match packing {
            Packing::Uniform => of.len() * (1 + k),
            Packing::Ragged => of.iter().map(|e| 1 + e.window.drafts).sum(),
        };
        self.programs.push(Program { class, k, rows, mtp, entries: from..self.entries.len() });
    }

    /// Its time under `costs`, in ms.
    pub fn ms(&self, costs: &BatchCosts) -> f64 {
        self.programs.iter().map(|p| costs.program_ms(p.rows, p.entries.len(), p.mtp)).sum()
    }

    /// The tokens it is expected to emit.
    pub fn tokens(&self) -> f64 {
        self.entries.iter().map(|e| e.window.expected_tokens()).sum()
    }
}

/// What a stream can do with a window of up to `k` drafts, for every `k`.
#[derive(Debug, Clone, Copy)]
struct Offer {
    class: (u32, bool),
    chains: [Chain; MAX_CHAINS + 1],
    /// The tokens it is expected to emit, and which chain does it with how many drafts.
    tokens: [f64; WINDOW_ROWS],
    best: [(usize, usize); WINDOW_ROWS],
    /// The time a token takes it at its best, in ms.
    token_ms: f64,
    /// What each MTP draft made for the step after would add to it, 0 for those it may not have.
    next: [f64; MAX_WINDOW_DRAFTS],
}

impl Offer {
    const NONE: Offer = Offer {
        class: (0, false),
        chains: [Chain::NONE; MAX_CHAINS + 1],
        tokens: [1.0; WINDOW_ROWS],
        best: [(0, 0); WINDOW_ROWS],
        token_ms: 1.0,
        next: [0.0; MAX_WINDOW_DRAFTS],
    };

    /// Of the drafts `lookup` and the MTP drafts at hand, which hold with `acceptance`, for windows of
    /// up to `most` drafts.
    fn new(ask: &Ask<'_>, lookup: &[Chain], acceptance: impl Fn(usize) -> f64, most: usize) -> Self {
        let mut o = Offer { class: (ask.class, ask.mtp.is_some()), ..Offer::NONE };
        let mtp = ask.mtp.and_then(|m| mtp_chain(m.tokens, &acceptance));
        for (at, chain) in lookup.iter().chain(&mtp).enumerate() {
            let mut chain = *chain;
            // As far as a copy says what the MTP drafts say, the surer of the two is right about it.
            for (i, m) in mtp.iter().flat_map(|m| m.tokens.iter().zip(&m.given).take(m.drafts)).enumerate() {
                if chain.tokens[i] != *m.0 {
                    break;
                }
                chain.given[i] = m.1.max(chain.given[i]);
            }
            o.chains[at] = chain;
            let (mut path, mut tokens) = (1.0, 1.0);
            for (i, given) in chain.given[..chain.drafts.min(ask.room).min(most)].iter().enumerate() {
                path *= given;
                tokens += path;
                if tokens > o.tokens[i + 1] {
                    (o.tokens[i + 1], o.best[i + 1]) = (tokens, (at, i + 1));
                }
            }
        }
        // A deeper window can hold what a shallower one does.
        for k in 1..WINDOW_ROWS {
            if o.tokens[k] <= o.tokens[k - 1] {
                (o.tokens[k], o.best[k]) = (o.tokens[k - 1], o.best[k - 1]);
            }
        }
        let mut path = 1.0;
        for (i, next) in o.next.iter_mut().enumerate().take(ask.mtp.map_or(0, |m| m.most.min(most))) {
            path *= acceptance(i);
            *next = path;
        }
        o
    }

    /// What a window of up to `k` drafts gets done: the time its tokens take at best.
    fn work(&self, k: usize) -> f64 {
        self.tokens[k] * self.token_ms
    }

    /// The window of up to `k` drafts.
    fn window(&self, k: usize) -> Chain {
        let (chain, drafts) = self.best[k];
        Chain { drafts, ..self.chains[chain] }
    }

    /// The most drafts it has a use for.
    fn deepest(&self) -> usize {
        self.best[MAX_WINDOW_DRAFTS].1
    }
}

/// Streams that share a program: a range of the order.
#[derive(Debug, Clone)]
struct Group {
    of: Range<usize>,
    /// Drafts of every window under [`Packing::Uniform`], of all of them together under
    /// [`Packing::Ragged`].
    drafts: usize,
    work: f64,
    ms: f64,
}

/// The best programs for the streams up to one of the order: the last of them holds those from `from` on.
#[derive(Debug, Clone, Copy)]
struct Cut {
    value: f64,
    from: usize,
    k: usize,
}

/// The drafters of a batch of streams, and what their next step runs.
#[derive(Debug, Clone)]
pub struct Coordinator {
    pool: DrafterPool,
    cfg: BatchConfig,
    offers: Vec<Offer>,
    /// The streams by class and by what depth is worth to them.
    order: Vec<usize>,
    groups: Vec<Group>,
    /// Uniform: sums of the offers' work up to a stream of the order, and the best cuts up to it.
    sums: Vec<[f64; WINDOW_ROWS]>,
    cuts: Vec<Cut>,
    /// Ragged: the most work of a group by the drafts it runs, from `WINDOW_ROWS` times its start on,
    /// and what each of its streams has of them.
    most: Vec<f64>,
    shares: Vec<[u8; MAX_PROGRAM_ROWS]>,
}

impl Coordinator {
    pub fn new(pool: DrafterPool, cfg: BatchConfig) -> Result<Self, SpecError> {
        if cfg.streams == 0 {
            return Err(SpecError::Config("a batch of at least one stream"));
        }
        if cfg.max_entries == 0 || cfg.max_entries > MAX_ENTRIES {
            return Err(SpecError::Config("1 to 16 entries per program"));
        }
        if cfg.max_window_rows == 0 || cfg.max_window_rows > WINDOW_ROWS {
            return Err(SpecError::Config("1 to 8 rows per window"));
        }
        if cfg.max_rows < cfg.max_window_rows {
            return Err(SpecError::Config("a program that holds a window"));
        }
        if cfg.depth != Depth::Searched && cfg.packing != Packing::Uniform {
            return Err(SpecError::Config("uniform windows unless their depth is searched for"));
        }
        cfg.costs.validate()?;
        let n = cfg.streams;
        Ok(Coordinator {
            pool,
            cfg,
            offers: Vec::with_capacity(n),
            order: Vec::with_capacity(n),
            groups: Vec::with_capacity(n),
            sums: vec![[0.0; WINDOW_ROWS]; n + 1],
            cuts: vec![Cut { value: 0.0, from: 0, k: 0 }; n + 1],
            most: vec![0.0; n * WINDOW_ROWS],
            shares: vec![[0; MAX_PROGRAM_ROWS]; n],
        })
    }

    pub fn config(&self) -> &BatchConfig {
        &self.cfg
    }

    pub fn pool(&self) -> &DrafterPool {
        &self.pool
    }

    /// To admit, release and evict streams.
    pub fn pool_mut(&mut self) -> &mut DrafterPool {
        &mut self.pool
    }

    /// Bytes held outside the value itself, fixed at construction.
    pub fn memory_bytes(&self) -> usize {
        fn bytes<T>(v: &Vec<T>) -> usize {
            v.capacity() * size_of::<T>()
        }
        let scratch = bytes(&self.offers) + bytes(&self.order) + bytes(&self.groups) + bytes(&self.sums) + bytes(&self.cuts) + bytes(&self.most);
        self.pool.memory_bytes() + scratch + bytes(&self.shares)
    }

    /// The step of the streams `asks`: every one of them is an entry of one program of `plan`. After
    /// it, [`extend`](Self::extend) tells what a stream emitted.
    ///
    /// Nothing is planned and no drafter has changed when it fails: with more streams than the batch
    /// may have, a lease that has ended, or one that asks twice.
    pub fn plan(&mut self, asks: &[Ask<'_>], plan: &mut Plan) -> Result<(), SpecError> {
        plan.clear();
        if asks.len() > self.cfg.streams {
            return Err(SpecError::Capacity("more streams than the batch was made for"));
        }
        for (i, ask) in asks.iter().enumerate() {
            let Some(lease) = ask.lease else { continue };
            self.pool.get(lease)?;
            if asks[..i].iter().any(|a| a.lease == ask.lease) {
                return Err(SpecError::Config("one ask per stream"));
            }
        }
        self.offers.clear();
        for ask in asks {
            let mut offer = self.offer(ask)?;
            offer.token_ms = self.token_ms(&offer, asks.len());
            self.offers.push(offer);
        }
        if self.cfg.depth == Depth::Searched {
            self.sort();
            self.search();
        } else {
            self.line_up();
        }
        for g in &self.groups {
            self.write(g, plan);
        }
        let rate = plan.tokens() / plan.ms(&self.cfg.costs);
        for p in plan.programs.iter_mut().filter(|p| p.mtp.is_some()) {
            let entries = &plan.entries[p.entries.clone()];
            if self.cfg.on_demand && entries.iter().all(Entry::copies) {
                p.mtp = Some(0);
                continue;
            }
            p.mtp = Some(match self.cfg.depth {
                Depth::Searched => self.mtp_drafts(entries, rate),
                Depth::Priced => self.mtp_drafts(entries, self.mtp_rate(entries.iter().map(|e| e.ask))),
                Depth::Full => entries.iter().map(|e| self.offers[e.ask].next.iter().take_while(|p| **p > 0.0).count()).max().unwrap_or(0),
            });
        }
        // An outcome of the MTP drafts at hand is one of a window of theirs, or of one that could
        // have been: those beside lookup drafts are of text that is easier than theirs.
        for program in &plan.programs {
            for e in &plan.entries[program.entries.clone()] {
                let Some(lease) = asks[e.ask].lease else { continue };
                self.pool.get_mut(lease)?.expect(asks[e.ask].mtp.filter(|_| !e.copies()).map_or(&[], |m| m.tokens));
            }
        }
        Ok(())
    }

    /// The tokens a stream emitted: the first one, then each step's.
    pub fn extend(&mut self, lease: Lease, emitted: &[TokenId]) -> Result<(), SpecError> {
        self.pool.extend(lease, emitted)
    }

    fn offer(&mut self, ask: &Ask<'_>) -> Result<Offer, SpecError> {
        let most = self.cfg.max_window_rows - 1;
        let Some(lease) = ask.lease else {
            // Its MTP drafts hold as often as they do at large.
            let acceptance = self.pool.config().mtp_acceptance;
            return Ok(Offer::new(ask, &[], |i| acceptance[i] as f64, most));
        };
        let d = self.pool.get_mut(lease)?;
        let most = most.min(d.config().max_drafts);
        d.offer();
        Ok(Offer::new(ask, d.copies().offered(), |i| d.mtp_acceptance(i), most))
    }

    /// The least ms per token of a program of streams like this one, as many as the step has or as a
    /// program takes.
    fn token_ms(&self, of: &Offer, streams: usize) -> f64 {
        let ms = |k: usize| {
            let entries = streams.min(self.cfg.entries(k));
            self.cfg.costs.program_ms(entries * (1 + k), entries, of.class.1.then_some(1)) / (entries as f64 * of.tokens[k])
        };
        (0..self.cfg.max_window_rows).map(ms).fold(f64::INFINITY, f64::min)
    }

    /// Orders the streams by class, and those of a class by what depth is worth to them; where
    /// windows need not be equal, as they were.
    fn sort(&mut self) {
        let offers = &self.offers;
        let depth = |i: usize| if self.cfg.packing == Packing::Uniform { offers[i].work(MAX_WINDOW_DRAFTS) - offers[i].work(0) } else { 0.0 };
        self.order.clear();
        self.order.extend(0..offers.len());
        self.order.sort_unstable_by(|&a, &b| offers[a].class.cmp(&offers[b].class).then(depth(b).total_cmp(&depth(a))).then(a.cmp(&b)));
    }

    /// Tokens per ms of the streams `of`, which run with the MTP drafter, when it alone drafts for them.
    fn mtp_rate(&self, of: impl ExactSizeIterator<Item = usize> + Clone) -> f64 {
        let entries = of.len();
        self.cfg.costs.mtp_cycle(entries, self.deepest(entries), |k| of.clone().map(|i| self.offers[i].next[k - 1]).sum()).1
    }

    /// The most drafts of the windows of a program of `entries` streams.
    fn deepest(&self, entries: usize) -> usize {
        self.cfg.max_window_rows.min(self.cfg.max_rows / entries) - 1
    }

    /// The programs without a search: the streams of a class in the order of the asks, as many in each as
    /// fit, and what [`Depth`] says of their windows.
    fn line_up(&mut self) {
        self.order.clear();
        self.order.extend(0..self.offers.len());
        self.order.sort_unstable_by_key(|&i| (self.offers[i].class, i));
        self.groups.clear();
        let mut from = 0;
        while from < self.order.len() {
            let class = self.offers[self.order[from]].class;
            let rest = self.order[from..].iter().map(|&i| &self.offers[i]).take_while(|o| o.class == class);
            let full = rest.clone().map(Offer::deepest).max().unwrap_or(0);
            let fit = self.cfg.entries(if self.cfg.depth == Depth::Full { full } else { 0 });
            let of = from..from + rest.count().min(fit);
            let drafts = if self.cfg.depth == Depth::Full { full } else { self.priced(&self.order[of.clone()], class.1) };
            from = of.end;
            self.groups.push(Group { of, drafts, work: 0.0, ms: 0.0 });
        }
    }

    /// How deep a program of the streams `of` is by [`BatchCosts::depth`].
    fn priced(&self, of: &[usize], mtp: bool) -> usize {
        let (costs, entries) = (&self.cfg.costs, of.len());
        let rate = if mtp { self.mtp_rate(of.iter().copied()) } else { entries as f64 / costs.program_ms(entries, entries, None) };
        costs.depth(entries, self.deepest(entries), rate, |k| of.iter().map(|&i| self.offers[i].tokens[k] - self.offers[i].tokens[k - 1]).sum())
    }

    /// Finds the programs that get the most done per ms, and returns how much that is.
    fn search(&mut self) -> f64 {
        let n = self.order.len();
        for (j, &i) in self.order.iter().enumerate() {
            self.sums[j + 1] = std::array::from_fn(|k| self.sums[j][k] + self.offers[i].work(k));
        }
        let mut rate = 0.0;
        for round in 0.. {
            self.groups.clear();
            let mut from = 0;
            while from < n {
                let class = self.offers[self.order[from]].class;
                let to = from + self.order[from..].iter().take_while(|&&i| self.offers[i].class == class).count();
                match self.cfg.packing {
                    Packing::Uniform => self.cut(from..to, class.1, rate),
                    Packing::Ragged => self.pack(from..to, class.1, rate, round == 0),
                }
                from = to;
            }
            let (work, ms) = self.groups.iter().fold((0.0, 0.0), |(work, ms), g| (work + g.work, ms + g.ms));
            // Each round's programs do more per ms than the last one's, until there are no better ones.
            if n == 0 || work <= rate * ms * (1.0 + 1e-9) {
                break;
            }
            rate = work / ms;
        }
        rate
    }

    /// The uniform programs for the streams `of` of the order, one class, that are worth the most.
    fn cut(&mut self, of: Range<usize>, mtp: bool, rate: f64) {
        let (c, mtp) = (&self.cfg, mtp.then_some(1));
        let program = |from: usize, to: usize, k: usize| {
            let entries = to - from;
            (self.sums[to][k] - self.sums[from][k], c.costs.program_ms(entries * (1 + k), entries, mtp))
        };
        self.cuts[of.start].value = 0.0;
        for to in of.start + 1..=of.end {
            let mut best = Cut { value: f64::NEG_INFINITY, from: of.start, k: 0 };
            let first = of.start.max(to.saturating_sub(c.entries(0)));
            for (from, before) in self.cuts[..to].iter().enumerate().skip(first) {
                for k in (0..c.max_window_rows).take_while(|&k| to - from <= c.entries(k)) {
                    let (work, ms) = program(from, to, k);
                    let value = before.value + work - rate * ms;
                    if value > best.value {
                        best = Cut { value, from, k };
                    }
                }
            }
            self.cuts[to] = best;
        }
        let mut to = of.end;
        while to > of.start {
            let Cut { from, k, .. } = self.cuts[to];
            let (work, ms) = program(from, to, k);
            self.groups.push(Group { of: from..to, drafts: k, work, ms });
            to = from;
        }
    }

    /// Ragged programs for the streams `of` of the order, one class: as few as hold them, each with
    /// the drafts that are worth the most.
    fn pack(&mut self, of: Range<usize>, mtp: bool, rate: f64, first: bool) {
        let mtp = mtp.then_some(1);
        let programs = of.len().div_ceil(self.cfg.entries(0));
        let size = of.len().div_ceil(programs);
        for from in of.clone().step_by(size) {
            let of = from..(from + size).min(of.end);
            if first {
                self.share(of.clone());
            }
            let entries = of.len();
            let mut best = (f64::NEG_INFINITY, Group { of: of.clone(), drafts: 0, work: 0.0, ms: 0.0 });
            for (drafts, &work) in self.most[from * WINDOW_ROWS..][..entries * MAX_WINDOW_DRAFTS + 1].iter().enumerate() {
                let ms = self.cfg.costs.program_ms(entries + drafts, entries, mtp);
                if work - rate * ms > best.0 {
                    best = (work - rate * ms, Group { of: of.clone(), drafts, work, ms });
                }
            }
            self.groups.push(best.1);
        }
    }

    /// The most work the streams `of` of the order get done in one program, by the drafts it runs, as
    /// many as it has rows for, and what each stream has of those.
    fn share(&mut self, of: Range<usize>) {
        let most = &mut self.most[of.start * WINDOW_ROWS..of.end * WINDOW_ROWS];
        most.fill(f64::NEG_INFINITY);
        most[0] = 0.0;
        let (mut drafts, room) = (0, self.cfg.max_rows - of.len());
        for at in of {
            let o = &self.offers[self.order[at]];
            drafts = room.min(drafts + o.deepest());
            for d in (0..=drafts).rev() {
                let mut best = (f64::NEG_INFINITY, 0);
                for k in 0..=o.deepest().min(d) {
                    if most[d - k] + o.work(k) > best.0 {
                        best = (most[d - k] + o.work(k), k);
                    }
                }
                (most[d], self.shares[at][d]) = (best.0, best.1 as u8);
            }
        }
    }

    /// Adds the program of a group to the plan, its MTP drafts still to be told.
    fn write(&self, g: &Group, plan: &mut Plan) {
        let (class, mtp) = self.offers[self.order[g.of.start]].class;
        let mut left = g.drafts;
        let entries = g.of.clone().rev().map(|at| {
            let k = match self.cfg.packing {
                Packing::Uniform => g.drafts,
                Packing::Ragged => self.shares[at][left] as usize,
            };
            left = left.saturating_sub(k);
            Entry { ask: self.order[at], window: self.offers[self.order[at]].window(k) }
        });
        let from = plan.entries.len();
        plan.push(class, self.cfg.packing, mtp.then_some(0), entries);
        // The order of the search changes from step to step. In that of the asks, a set of streams
        // that stays together keeps its places in the program.
        plan.entries[from..].sort_unstable_by_key(|e| e.ask);
    }

    /// How many drafts the MTP drafter makes behind a program for each of its entries, at `rate` tokens
    /// per ms: as many as pay for the streams that are likely to verify them, and one at least where
    /// one may be made. A drafter that is not run cannot show that it has recovered.
    fn mtp_drafts(&self, entries: &[Entry], rate: f64) -> usize {
        // The step after a copy that goes on has no use for them.
        self.drafts_for(entries, rate, f64::NEG_INFINITY, |e| if e.copies() { 1.0 - e.window.holds() } else { 1.0 })
    }

    /// `needs`: how likely an entry has a use for them. `least`: what they have to be worth.
    fn drafts_for(&self, entries: &[Entry], rate: f64, least: f64, needs: impl Fn(&Entry) -> f64) -> usize {
        let (c, n) = (&self.cfg.costs, entries.len());
        let mut best = (0, least);
        let mut worth = 0.0;
        for i in 0..self.cfg.max_window_rows - 1 {
            // Verifying it takes another row.
            let row = c.row_price(n, i + 1, rate);
            if entries.iter().all(|e| self.offers[e.ask].next[i] == 0.0) {
                break;
            }
            let draft_ms = c.program_ms(n, n, Some(i + 1)) - c.program_ms(n, n, if i == 0 { None } else { Some(i) });
            worth += entries.iter().map(|e| needs(e) * (self.offers[e.ask].next[i] - row).max(0.0)).sum::<f64>() - rate * draft_ms;
            if worth > best.1 {
                best = (i + 1, worth);
            }
        }
        best.0
    }

    /// Behind a program of copies that made no MTP drafts ([`BatchConfig::on_demand`]), whose tokens its
    /// streams have been told: how many to make now, for those of its entries that `asks` for some.
    pub fn behind(&self, entries: &[Entry], rate: f64, asks: impl Fn(&Entry) -> bool) -> usize {
        self.drafts_for(entries, rate, 0.0, |e| asks(e) as u8 as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::HybridConfig;
    use crate::lookup::LookupConfig;
    use crate::rng::SplitMix64;

    fn hybrid() -> HybridConfig {
        HybridConfig { lookup: LookupConfig { capacity: 1 << 10, ..Default::default() }, ..Default::default() }
    }

    fn coordinator(cfg: BatchConfig) -> Coordinator {
        Coordinator::new(DrafterPool::new(cfg.streams, hybrid()).unwrap(), cfg).unwrap()
    }

    #[test]
    fn a_program_costs_what_the_step_model_says() {
        let c = BatchCosts::of(&StepModel::REFERENCE, Head::Screen);
        // One stream: its step.
        let alone = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        for (k, ms) in alone.window_ms.iter().enumerate() {
            assert!((c.program_ms(1 + k, 1, None) - ms).abs() < 1e-9, "{k} drafts: {} against {ms}", c.program_ms(1 + k, 1, None));
        }
        assert!((c.draft_ms[1] - alone.draft_ms).abs() < 1e-9);
        // Eight streams at K = 0 with the full head: ADR-009's 25.93 ms.
        let full = BatchCosts::of(&StepModel::REFERENCE, Head::Full);
        assert!((full.program_ms(8, 8, None) - 25.93).abs() < 0.01, "{}", full.program_ms(8, 8, None));
        // A 25th row takes another pass.
        assert!(c.rows_ms[25] - c.rows_ms[24] > 10.0 && c.rows_ms[24] - c.rows_ms[23] < 1.0);
    }

    #[test]
    fn the_batch_fit_goes_through_what_main_measured() {
        let c = BatchCosts::device();
        assert!((c.program_ms(3, 1, Some(2)) - 18.45).abs() < 0.02, "{}", c.program_ms(3, 1, Some(2)));
        // Streams, and their steps at K = 1 and K = 2 (ADR-003 at 4546809).
        let steps = [(2, 22.4, 25.5), (3, 26.2, 30.8), (4, 28.9, 36.2), (5, 33.3, 44.5), (6, 37.4, 49.7), (8, 44.2, 59.1)];
        for (streams, one, two) in steps {
            for (k, ms) in [(1, one), (2, two)] {
                let fit = c.program_ms(streams * (1 + k), streams, Some(k));
                assert!((fit / ms - 1.0).abs() < 0.04, "{streams} streams, K = {k}: {fit} against {ms}");
            }
        }
        // Without drafts it measured 28.0 to 28.5 ms at 8.
        assert!((c.program_ms(8, 8, None) - 28.25).abs() < 0.5, "{}", c.program_ms(8, 8, None));
    }

    /// By brute force: no other depth is worth more, and no other cycle of the MTP drafter is faster.
    #[test]
    fn a_program_is_as_deep_as_its_rows_pay_for() {
        let mut rng = SplitMix64(9);
        let mut depths = [0; WINDOW_ROWS];
        for costs in [BatchCosts::device(), BatchCosts::measured(), BatchCosts::of(&StepModel::REFERENCE, Head::Screen)] {
            for _ in 0..600 {
                let entries = 1 + rng.below(8) as usize;
                let most = WINDOW_ROWS.min(24 / entries) - 1;
                // Of the drafts of each stream, fewer and fewer hold.
                let (mut left, sure) = (entries as f64, rng.unit());
                let held: Vec<f64> = (0..most)
                    .map(|_| {
                        left *= 1.0 - (1.0 - sure) * rng.unit();
                        left
                    })
                    .collect();
                let (drafts, rate) = costs.mtp_cycle(entries, most.min(2), |k| held[k - 1]);
                let tokens = |k: usize| entries as f64 + held[..k].iter().sum::<f64>();
                let of = |k: usize| tokens(k) / costs.program_ms(entries * (1 + k), entries, Some(k));
                assert!((rate / of(drafts) - 1.0).abs() < 1e-9 && (0..=most.min(2)).all(|k| of(k) <= rate * (1.0 + 1e-9)));

                let k = costs.depth(entries, most, rate, |k| held[k - 1]);
                let worth = |k: usize| tokens(k) - rate * costs.program_ms(entries * (1 + k), entries, None);
                assert!((0..=most).all(|other| worth(other) <= worth(k) + 1e-9), "{k} of {most} drafts for {entries} streams, {held:?}");
                let price = |k: usize| costs.row_price(entries, k, rate);
                assert!(k == 0 || held[k - 1] / entries as f64 >= price(k) - 1e-9, "the last row pays by itself");
                assert!(k == most || held[k] / entries as f64 <= price(k + 1) + 1e-9, "and the next one would not");
                depths[k] += 1;
            }
        }
        assert!(depths.iter().all(|&n| n > 20), "{depths:?}");
    }

    /// Streams, and the tok/s main measured with one and with two MTP drafts for each (ADR-003).
    const BY_DRAFTS: [(usize, f64, f64); 6] =
        [(2, 152.5, 165.8), (3, 192.0, 199.9), (4, 226.6, 219.4), (5, 246.2, 222.7), (6, 264.9, 241.4), (8, 300.4, 272.4)];

    #[test]
    fn the_rule_makes_the_drafts_main_measured_to_be_best() {
        for costs in [BatchCosts::device(), BatchCosts::measured()] {
            for (streams, one, two) in BY_DRAFTS {
                // Of that suite: 1.69 tokens a step with one draft, 2.06 with two.
                let (drafts, _) = costs.mtp_cycle(streams, 2, |k| streams as f64 * [0.69, 0.37][k - 1]);
                // At three streams main has two drafts 4 % ahead and the costs have one ahead by 2 %: they
                // are 3 % off at both steps, one each way.
                assert_eq!(drafts, if two > one && streams != 3 { 2 } else { 1 }, "{streams} streams");
            }
            // How often the second draft has to hold behind the first for two to be best at eight: 87 % of
            // the times by these costs, about 82 % by the steps themselves, says ADR-003.
            let least = (0..100).map(|p| p as f64 / 100.0).find(|p| costs.mtp_cycle(8, 2, |k| 8.0 * [0.69, 0.69 * p][k - 1]).0 == 2);
            assert_eq!(least, Some(0.87));
        }
    }

    /// Chains as drafters offer them, most of them short of certain.
    fn chains(rng: &mut SplitMix64) -> Vec<Chain> {
        let sure = rng.unit();
        (0..rng.below(3))
            .map(|_| {
                let mut c = Chain { drafts: 1 + rng.below(7) as usize, ..Chain::NONE };
                for given in &mut c.given {
                    *given = 1.0 - (1.0 - sure) * rng.unit();
                }
                c
            })
            .collect()
    }

    /// Streams with drafts of all sorts, put into the coordinator as [`Coordinator::plan`] does.
    fn random_offers(c: &mut Coordinator, rng: &mut SplitMix64, streams: usize, classes: u64) {
        c.offers.clear();
        for _ in 0..streams {
            let mtp = MtpDrafts { tokens: &[1, 2][..rng.below(3) as usize], most: 2 };
            let ask = Ask { lease: None, class: rng.below(classes) as u32, room: rng.below(9) as usize, mtp: Some(mtp) };
            let acceptance = [rng.unit(), rng.unit()];
            let mut offer = Offer::new(&ask, &chains(rng), |i| acceptance[i], c.cfg.max_window_rows - 1);
            offer.token_ms = c.token_ms(&offer, streams);
            c.offers.push(offer);
        }
        c.sort();
    }

    /// Work and ms of every way to put `streams` into programs, by brute force.
    fn every_plan(c: &Coordinator, streams: &[usize], done: (f64, f64), each: &mut impl FnMut(f64, f64)) {
        let Some((&first, rest)) = streams.split_first() else { return each(done.0, done.1) };
        // The first stream's program: with any of the others.
        for with in 0..1u32 << rest.len() {
            let (mut group, mut others) = (vec![first], vec![]);
            for (i, &s) in rest.iter().enumerate() {
                if with >> i & 1 == 1 {
                    group.push(s)
                } else {
                    others.push(s)
                }
            }
            if group.len() > c.cfg.max_entries || group.iter().any(|&s| c.offers[s].class != c.offers[first].class) {
                continue;
            }
            let n = group.len();
            let mut depths = vec![0; n];
            loop {
                let drafts: usize = depths.iter().sum();
                let uniform = depths.iter().all(|&k| k == depths[0]);
                if n + drafts <= c.cfg.max_rows && (uniform || c.cfg.packing == Packing::Ragged) {
                    let work: f64 = group.iter().zip(&depths).map(|(&s, &k)| c.offers[s].work(k)).sum();
                    every_plan(c, &others, (done.0 + work, done.1 + c.cfg.costs.program_ms(n + drafts, n, Some(1))), each);
                }
                let Some(at) = depths.iter().position(|&k| k + 1 < c.cfg.max_window_rows) else { break };
                depths[at] += 1;
                depths[..at].fill(0);
            }
        }
    }

    #[test]
    fn no_other_plan_gets_more_done_per_ms() {
        let mut rng = SplitMix64(77);
        let model = BatchCosts::of(&StepModel::REFERENCE, Head::Screen);
        // The last costs make another pass over the weights free, so that streams of one class part.
        for (costs, parts) in [(model, 0), (BatchCosts::device(), 0), (BatchCosts::line(0.0, 1.0), 15)] {
            for (packing, max_window_rows, max_rows, trials) in
                [(Packing::Uniform, 8, 40, 300), (Packing::Uniform, 8, 11, 300), (Packing::Uniform, 4, 24, 300), (Packing::Ragged, 4, 24, 60)]
            {
                let (mut parted, mut short) = (0, 0);
                for trial in 0..trials {
                    let mut c = coordinator(BatchConfig { packing, max_window_rows, max_rows, costs, max_entries: 5, ..BatchConfig::new(5) });
                    let streams = 1 + rng.below(5) as usize;
                    random_offers(&mut c, &mut rng, streams, 1 + u64::from(packing == Packing::Uniform));
                    let rate = c.search();
                    let mut best = 0.0f64;
                    every_plan(&c, &(0..streams).collect::<Vec<_>>(), (0.0, 0.0), &mut |work, ms| best = best.max(work / ms));
                    // Exact for any one program. The order that streams part in is a guess, and a good one.
                    assert!(rate <= best * (1.0 + 1e-9) && rate > best * 0.999, "trial {trial}: {rate}, of {best}");
                    short += usize::from(rate < best * (1.0 - 1e-9));
                    let classes = 1 + c.order.windows(2).filter(|w| c.offers[w[0]].class != c.offers[w[1]].class).count();
                    parted += usize::from(c.groups.len() > classes);
                }
                assert!(short * 100 <= trials && (packing == Packing::Uniform || short == 0), "{packing:?}: {short} of {trials} fall short");
                assert!(packing == Packing::Ragged || parted >= parts, "{packing:?}: {parted} of {trials} part by choice");
            }
        }
    }

    /// Streams with texts of their own that repeat themselves, each with a drafter but the last, and
    /// what a step may ask of them.
    #[test]
    fn a_plan_has_every_stream_once_and_no_window_it_cannot_run() {
        let mut rng = SplitMix64(5);
        let (mut plan, mut lookup, mut mtp, mut parted) = (Plan::new(12), 0, 0, 0);
        for trial in 0..800 {
            let (packing, depth) =
                [(Packing::Uniform, Depth::Searched), (Packing::Ragged, Depth::Searched), (Packing::Uniform, Depth::Priced), (Packing::Uniform, Depth::Full)]
                    [trial % 4];
            let (max_entries, max_window_rows) = (1 + rng.below(8) as usize, 1 + rng.below(8) as usize);
            let max_rows = max_window_rows + rng.below(40) as usize;
            let cfg = BatchConfig { packing, depth, max_entries, max_rows, max_window_rows, ..BatchConfig::new(12) };
            let mut c = coordinator(cfg);
            let streams = rng.below(13) as usize;
            let leases: Vec<Option<Lease>> = (0..streams)
                .map(|i| {
                    let period = 3 + rng.below(9);
                    let text: Vec<TokenId> = (0..rng.below(40)).map(|t| (100 * i as u64 + t % period) as TokenId).collect();
                    (i != 11).then(|| c.pool_mut().admit(&text).unwrap())
                })
                .collect();
            let asks: Vec<Ask<'_>> = leases
                .iter()
                .map(|&lease| {
                    let drafts = MtpDrafts { tokens: &[1, 2][..rng.below(3) as usize], most: rng.below(3) as usize };
                    Ask { lease, class: rng.below(2) as u32, room: rng.below(10) as usize, mtp: (rng.below(4) > 0).then_some(drafts) }
                })
                .collect();
            c.plan(&asks, &mut plan).unwrap();
            let mut seen: Vec<usize> = plan.programs().iter().flat_map(|p| plan.entries(p)).map(|e| e.ask).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..streams).collect::<Vec<_>>(), "trial {trial}");
            for p in plan.programs() {
                let entries = plan.entries(p);
                assert!(!entries.is_empty() && entries.len() <= max_entries && p.rows <= max_rows && p.k < max_window_rows);
                assert!(entries.windows(2).all(|w| w[0].ask < w[1].ask), "in the order of the asks");
                let drafts: usize = entries.iter().map(|e| e.window.drafts).sum();
                assert_eq!(p.rows, entries.len() + if packing == Packing::Uniform { entries.len() * p.k } else { drafts });
                assert!(entries.iter().map(|e| e.window.drafts).max() == Some(p.k), "no row that nobody uses");
                for e in entries {
                    let ask = &asks[e.ask];
                    assert_eq!((ask.class, ask.mtp.is_some()), (p.class, p.mtp.is_some()));
                    assert!(e.window.drafts <= ask.room);
                    if e.window.drafts > 0 && !e.copies() {
                        let at_hand = ask.mtp.unwrap().tokens;
                        assert_eq!(e.window.tokens[..e.window.drafts], at_hand[..e.window.drafts]);
                        mtp += 1;
                    } else if e.copies() {
                        let offered = c.pool().get(ask.lease.unwrap()).unwrap().copies().offered();
                        assert!(offered.iter().any(|o| o.source == e.window.source && o.tokens == e.window.tokens));
                        lookup += 1;
                    }
                }
                let most = entries.iter().map(|e| asks[e.ask].mtp.map_or(0, |m| m.most)).max().unwrap().min(max_window_rows - 1);
                assert!(p.mtp.is_none_or(|made| made <= most && (made > 0) == (most > 0)), "{p:?}, at most {most}");
            }
            parted += usize::from(plan.programs().len() > 1);
            assert!(plan.ms(&cfg.costs) > 0.0 || streams == 0);
            assert!(plan.tokens() >= streams as f64);
        }
        assert!(lookup > 2_000 && mtp > 400 && parted > 200, "{lookup} lookup windows, {mtp} of MTP drafts, {parted} steps of several programs");
    }

    /// A text that repeats `n` tokens, and is about to do so again.
    fn repeating(from: TokenId, n: u32) -> Vec<TokenId> {
        (0..6 * n).map(|i| from + i % n).collect()
    }

    #[test]
    fn a_draft_that_pays_alone_need_not_pay_beside_others() {
        let planned = |streams: usize, copies: usize, packing, depth| {
            let mut c = coordinator(BatchConfig { packing, depth, ..BatchConfig::new(8) });
            let mut plan = Plan::new(8);
            let leases: Vec<Lease> = (0..streams)
                .map(|i| {
                    let text = if i < copies { repeating(1_000 * i as TokenId, 20) } else { (0..100).map(|t| 90_000 + 1_000 * i as TokenId + t).collect() };
                    c.pool_mut().admit(&text).unwrap()
                })
                .collect();
            let mtp = Some(MtpDrafts { tokens: &[7, 8], most: 2 });
            let asks: Vec<Ask<'_>> = leases.iter().map(|&l| Ask { lease: Some(l), class: 0, room: 7, mtp }).collect();
            c.plan(&asks, &mut plan).unwrap();
            let mut drafts = vec![0; streams];
            plan.programs().iter().flat_map(|p| plan.entries(p)).for_each(|e| drafts[e.ask] = e.window.drafts);
            (drafts, plan.programs().iter().map(|p| p.rows).collect::<Vec<_>>())
        };
        let depths = |streams, copies, packing| planned(streams, copies, packing, Depth::Searched);
        // A stream that copies runs to the end of the window, alone or among its like: three of them
        // fill a program that way. Eight fill one with 3 rows each: any deeper they would need another
        // program, and another pass over the weights.
        assert_eq!(depths(1, 1, Packing::Uniform), (vec![7], vec![8]));
        assert_eq!(depths(3, 3, Packing::Uniform), (vec![7; 3], vec![24]));
        assert_eq!(depths(8, 8, Packing::Uniform), (vec![2; 8], vec![24]));
        // Beside seven that do not, its depth costs eight rows a draft: no more than pay for them too.
        // Three that copy carry a second draft for all eight.
        assert_eq!(depths(8, 1, Packing::Uniform), (vec![1; 8], vec![16]));
        assert_eq!(depths(8, 3, Packing::Uniform), (vec![2; 8], vec![24]));
        // Where a row is its stream's alone it has them all.
        assert_eq!(depths(8, 1, Packing::Ragged), (vec![7, 1, 1, 1, 1, 1, 1, 1], vec![22]));
        // Streams that draft with the MTP drafter alone: a second draft for up to four of them, and one
        // from five on.
        let alone = |streams| depths(streams, 0, Packing::Uniform).0;
        assert_eq!([1, 3, 4, 5, 8].map(|n| alone(n)[0]), [2, 2, 2, 1, 1]);
        // The rule without the search says the same of streams that are alike.
        let priced = |streams, copies| planned(streams, copies, Packing::Uniform, Depth::Priced);
        for streams in 1..=6 {
            assert_eq!([0, streams].map(|copies| priced(streams, copies)), [0, streams].map(|copies| depths(streams, copies, Packing::Uniform)));
        }
        // Where they are not it goes deeper: the tokens of a copy count as much as any there, and in the
        // search as little as they cost.
        assert_eq!((depths(2, 1, Packing::Uniform).1, priced(2, 1).1), (vec![6], vec![16]));
        // Nobody asks what the rows cost: three streams have the whole window in a program.
        assert_eq!(planned(8, 1, Packing::Uniform, Depth::Full), (vec![7, 2, 2, 2, 2, 2, 2, 2], vec![24, 15]));
    }

    #[test]
    fn the_mtp_drafter_makes_what_is_likely_to_be_verified() {
        let made = |copies: bool, second: f32, most: usize, max_window_rows: usize| {
            let mut mtp_acceptance = [second; MAX_WINDOW_DRAFTS];
            mtp_acceptance[0] = 0.65;
            let pool = DrafterPool::new(8, HybridConfig { mtp_acceptance, ..hybrid() }).unwrap();
            let mut c = Coordinator::new(pool, BatchConfig { max_window_rows, ..BatchConfig::new(8) }).unwrap();
            let mut plan = Plan::new(8);
            let text = if copies { repeating(5, 30) } else { vec![1, 2, 3] };
            let leases: Vec<Lease> = (0..8).map(|_| c.pool_mut().admit(&text).unwrap()).collect();
            let asks: Vec<Ask<'_>> = leases.iter().map(|&l| Ask { lease: Some(l), class: 0, room: 7, mtp: Some(MtpDrafts { tokens: &[], most }) }).collect();
            c.plan(&asks, &mut plan).unwrap();
            plan.programs()[0].mtp.unwrap()
        };
        assert_eq!((made(false, 0.9, 2, 8), made(false, 0.62, 2, 8)), (2, 1), "eight streams take a second one only where it holds");
        assert_eq!(made(true, 0.62, 2, 8), 1, "copies that go on have no use for it, and one is made to stay in touch");
        assert_eq!((made(false, 0.62, 0, 8), made(false, 0.62, 1, 8)), (0, 1));
        assert_eq!((made(false, 0.62, 2, 1), made(false, 0.62, 2, 2)), (0, 1), "no more than a window holds");
    }

    #[test]
    fn a_copy_that_says_what_the_mtp_drafts_say_is_the_surer_for_it() {
        let copy = Chain { drafts: 4, tokens: [1, 2, 3, 4, 0, 0, 0], given: [0.3, 0.4, 0.9, 0.9, 0.0, 0.0, 0.0], ..Chain::NONE };
        let offer = |tokens: &[TokenId]| {
            let ask = Ask { lease: None, class: 0, room: 7, mtp: Some(MtpDrafts { tokens, most: 2 }) };
            Offer::new(&ask, &[copy], |i| [0.6, 0.7][i], 7)
        };
        // They agree: one window, with the MTP drafts' word for the first two and the copy behind them.
        let agreed = offer(&[1, 2]);
        assert_eq!((agreed.window(7).drafts, agreed.window(7).given[..4].to_vec()), (4, vec![0.6f64, 0.7, 0.9, 0.9]));
        assert!((agreed.tokens[7] - (1.0 + 0.6 + 0.42 + 0.378 + 0.3402)).abs() < 1e-9);
        // They part at the second token, and at the first.
        assert_eq!(offer(&[1, 9]).chains[0].given[..2], [0.6, 0.4]);
        assert_eq!(offer(&[9, 2]).chains[0], copy);
        assert_eq!(offer(&[9, 2]).window(2).source, Source::Mtp, "0.6 + 0.42 against 0.3 + 0.12");
    }

    #[test]
    fn a_stream_learns_from_its_own_steps() {
        let mut c = coordinator(BatchConfig::new(3));
        let mut plan = Plan::new(3);
        let [a, b] = [&[1, 2, 3][..], &repeating(50, 9)].map(|text| c.pool_mut().admit(text).unwrap());
        let ask = |lease, tokens| Ask { lease, class: 0, room: 7, mtp: Some(MtpDrafts { tokens, most: 2 }) };
        let acceptance = |c: &Coordinator, l: Lease| [0, 1].map(|i| c.pool().get(l).unwrap().mtp_acceptance(i));
        let prior = acceptance(&c, a);
        // `a` verifies MTP drafts, `b` its copy, and a third stream has no drafter.
        c.plan(&[ask(Some(a), &[10, 11]), ask(Some(b), &[12, 13]), ask(None, &[14, 15])], &mut plan).unwrap();
        c.extend(a, &[10, 99]).unwrap();
        c.extend(b, &[12, 13]).unwrap();
        let [first, second] = acceptance(&c, a);
        assert!(first > prior[0] && second < prior[1], "the first held, the second did not");
        assert_eq!(acceptance(&c, b), prior, "beside a copy they say nothing");
        // Told once.
        c.extend(a, &[10, 11]).unwrap();
        assert_eq!(acceptance(&c, a), [first, second]);
        // A draft that did not run is compared all the same, or a drafter once found bad would stay so.
        c.plan(&[Ask { room: 0, ..ask(Some(a), &[10, 11]) }], &mut plan).unwrap();
        assert_eq!(plan.programs()[0].k, 0);
        c.extend(a, &[10]).unwrap();
        assert!(acceptance(&c, a)[0] > first);
    }

    #[test]
    fn what_cannot_be_planned_changes_nothing() {
        let mut c = coordinator(BatchConfig::new(2));
        let mut plan = Plan::new(2);
        let [a, b] = [5, 6].map(|t| c.pool_mut().admit(&repeating(t, 1)).unwrap());
        let ask = |lease| Ask { lease: Some(lease), class: 0, room: 7, mtp: None };
        assert!(matches!(c.plan(&[ask(a), ask(b), ask(a)], &mut plan), Err(SpecError::Capacity(_))));
        assert!(matches!(c.plan(&[ask(a), ask(a)], &mut plan), Err(SpecError::Config(_))));
        c.pool_mut().release(b).unwrap();
        assert!(matches!(c.plan(&[ask(a), ask(b)], &mut plan), Err(SpecError::Lease(_))));
        assert!(plan.programs().is_empty() && c.pool().get(a).unwrap().copies().offered().is_empty(), "nobody was asked");
        assert!(matches!(c.extend(b, &[1]), Err(SpecError::Lease(_))));
        c.plan(&[], &mut plan).unwrap();
        assert!(plan.programs().is_empty());
        c.plan(&[ask(a)], &mut plan).unwrap();
        assert_eq!((plan.programs()[0].k, plan.programs()[0].mtp), (7, None));
        let pool = || DrafterPool::new(1, hybrid()).unwrap();
        let ok = BatchConfig::new(1);
        let mut costs = ok.costs;
        costs.rows_ms[5] = f64::NAN;
        let negative = BatchCosts { batch_ms: -1.0, ..ok.costs };
        let backwards = BatchCosts { draft_ms: [-1.0; MAX_ENTRIES + 1], ..ok.costs };
        for cfg in [
            BatchConfig { streams: 0, ..ok },
            BatchConfig { max_entries: 0, ..ok },
            BatchConfig { max_entries: 17, ..ok },
            BatchConfig { max_window_rows: 0, ..ok },
            BatchConfig { max_window_rows: 9, ..ok },
            BatchConfig { max_rows: 7, ..ok },
            BatchConfig { costs, ..ok },
            BatchConfig { costs: negative, ..ok },
            BatchConfig { costs: backwards, ..ok },
            BatchConfig { packing: Packing::Ragged, depth: Depth::Priced, ..ok },
            BatchConfig { packing: Packing::Ragged, depth: Depth::Full, ..ok },
        ] {
            assert!(matches!(Coordinator::new(pool(), cfg), Err(SpecError::Config(_))));
        }
    }
}

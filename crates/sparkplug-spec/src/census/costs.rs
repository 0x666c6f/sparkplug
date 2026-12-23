//! What a step program over the windows of several streams costs, by its rows: the prices of the verdict on
//! trees (docs/V2_SPEC_TREE.md §2.6 and §7.8). What the engine picks its windows by is a table of whole
//! steps (`sparkplug_core::engine::StepCosts`), which has no row that branches and no expert in it.
use crate::hybrid::{StepCosts, MAX_WINDOW_DRAFTS};
use crate::projection::{Drafter, Head, StepModel, Window};

/// Entries a program can have, on the device and in the reference backend (`SPK_MAX_ENTRIES`).
const MAX_ENTRIES: usize = 16;
const MAX_PROGRAM_ROWS: usize = MAX_ENTRIES * (MAX_WINDOW_DRAFTS + 1);

/// Routed experts one row of the MTP block reads, and their size: CUDA_KERNELS.md, K08.
const MTP_EXPERTS: f64 = 10.0;
const MTP_EXPERT_MB: f64 = 3.342_336;

/// What a step program costs, in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchCosts {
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
    /// window that branches saves or adds.
    pub expert_ms: f64,
}

impl BatchCosts {
    /// Rows that one launch of the device's batch kernels serves (`SPK_STEP_ROWS`, `k03_batch.cu`): more
    /// take another pass over the weights.
    pub const ROWS_PER_LAUNCH: f64 = 32.0;

    /// How many of `streams` streams share a program, which has an entry for each: 1 to 16.
    pub(super) fn sharing(streams: usize) -> usize {
        streams.clamp(1, MAX_ENTRIES)
    }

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

    /// The batch fit: the device as main has it at d97241c `[ESTIMATE]`. A line through the steps it
    /// timed there, of 2 to 8 streams at K = 0, 1 and 2 (ADR-003), which misses none by more than 4 %.
    /// The step of a lone slot, 18.45 ms at K = 2 (ITL p50, 411c82a), is faster than such a line has
    /// it, so a program of several streams takes 2.1 ms more than its rows and entries.
    ///
    /// An expert is what K06 takes for it, in 28 blocks. Its two launches take 99.1 and 98.3 µs for 24
    /// routes over 24 experts, and 52.7 and 59.0 for 24 over 12 `[MEASURED]` (main at e9a437f).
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
    /// e9a437f): 4 different rows for 16.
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

    /// A program of `rows` rows, up to 128, over `entries` streams, up to 16. `mtp`: the drafts the MTP drafter
    /// makes behind it for each of them, `None` where it does not run.
    pub fn program_ms(&self, rows: usize, entries: usize, mtp: Option<usize>) -> f64 {
        let shared = if entries > 1 { self.batch_ms } else { 0.0 };
        self.rows_ms[rows] + shared + entries as f64 * self.entry_ms + mtp.map_or(0.0, |drafts| drafts.max(1) as f64 * self.draft_ms[entries])
    }
}

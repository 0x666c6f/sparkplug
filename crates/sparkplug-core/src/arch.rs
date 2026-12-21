//! `ModelArch`: an architecture is a program over kernel families (ARCHITECTURE.md §3.2).
use std::collections::HashMap;

use crate::backend::{Backend, Buf, Dev};
use crate::error::ArchError;
use crate::ids::{ArchId, Position, RecipeId, TokenId};
use crate::weights::{TensorFormat, TensorRole, WeightStore};

/// Prompt-rendering dialect of an architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDialect {
    /// Tekken v15 (`mistral_common`).
    MistralV15,
    /// No template: `<s>` followed by the tokenised text.
    Raw,
}

/// Static facts about an architecture.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchSpec {
    pub name: &'static str,
    pub vocab_size: u32,
    pub d_model: u32,
    pub n_blocks: u16,
    pub max_context: u32,
    pub max_k: u8,
    pub bos: TokenId,
    pub eos: TokenId,
    pub dialect: ChatDialect,
}

/// Per-token and per-sequence state sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateGeometry {
    pub kv_layers: u16,
    pub kv_row_bytes: u32,
    pub index_key_bytes: u32,
    /// Bytes of one ring entry / one GDP checkpoint (all GDP mixers).
    pub recurrent_bytes: u64,
    pub checkpoint_grid: u32,
    pub ring_entries: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadMode {
    /// Q2 screen, then the exact rescore of its candidates; K14 samples from the candidates.
    Screen,
    /// The full INT4 head: logits of every token for every row.
    Full,
    /// `Screen`, and the full logits next to it so the host can check the screen (`--head-audit`).
    Audit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepPart {
    /// Trunk, head, K14 sampling, the drafter's window pass, K14 verification, the drafts.
    Whole,
    /// Trunk and head only: the host samples from the logits it leaves.
    TargetOnly,
    /// Everything after sampling, from the tokens the host wrote to `ProgramOutputs::sampled`:
    /// the drafter's window pass, K14 verification, the drafts.
    DraftOnly,
    /// The head alone, over the readout the trunk left in scratch: the full logits of a step
    /// whose Q2 screen overflowed, for the host to sample.
    HeadOnly,
}

/// What the MTP drafter does in a step, once the rows are sampled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Drafter {
    /// Nothing: the artifact has no drafter, or the request never speculates.
    #[default]
    Off,
    /// Write the MTP block's KV rows and indexer keys for the window, so that the drafter's
    /// context stays whole while a step produces no drafts.
    Track,
    /// As `Track`, then this many drafts for the next step.
    Draft(u8),
}

impl Drafter {
    /// Drafts the next step finds in `window_ids[1…]`.
    pub fn drafts(self) -> u8 {
        match self {
            Drafter::Draft(n) => n,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StepShape {
    /// Drafts verified by this step: the window has `1 + k` rows.
    pub k: u8,
    pub head: HeadMode,
    pub part: StepPart,
    pub drafter: Drafter,
}

/// How the first token is produced, after the last prefill pass left the logits of its last row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FirstToken {
    /// K14 samples the token; otherwise the host wrote it (see [`BoundArch::emit_first`]).
    pub sample: bool,
    pub drafter: Drafter,
}

/// Grid positions (multiples of 64) inside one prefill pass at which a GDP checkpoint is wanted.
/// 128 bits cover the 8,192 rows of the largest pass. Bit `i` ↔ position `first_grid + 64·i`, where `first_grid` is the first multiple of 64 strictly
/// greater than the pass start. The checkpoint at `P` is the state after tokens `[0, P)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GridBitmap(pub u128);

impl GridBitmap {
    pub fn first_grid(start: Position) -> Position {
        (start / 64 + 1) * 64
    }
    pub fn positions(&self, start: Position) -> Vec<Position> {
        let g0 = Self::first_grid(start);
        (0..128).filter(|i| self.0 >> i & 1 == 1).map(|i| g0 + 64 * i).collect()
    }
    pub fn count(&self) -> u32 {
        self.0.count_ones()
    }
}

/// One prefill pass over `len` positions starting at `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillRows {
    pub start: Position,
    pub len: u32,
    /// Produce logits for the last row of the pass.
    pub want_logits: bool,
    pub checkpoints: GridBitmap,
    /// Ring entry holding the state before the pass, and the entry receiving the state after it.
    pub ring_in: u32,
    pub ring_out: u32,
    /// Also write the MTP block's KV rows and indexer keys of the pass (a request that
    /// speculates). Row `r` pairs the final hidden vector of its position with the token after
    /// it, so the id buffer then holds `len + 1` ids. For the last pass the extra id is the first
    /// emitted token, and its rows are written by [`BoundArch::emit_first`] once that token exists.
    pub mtp: bool,
}

/// A (role, layer, format) the architecture needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorReq {
    pub role: TensorRole,
    pub layer: Option<u16>,
    pub format: TensorFormat,
    pub shape: Vec<u32>,
}

/// Limits that size scratch memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_prefill_rows: u32,
    pub max_step_rows: u32,
    pub max_context: u32,
}

/// Named scratch buffers with sizes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScratchPlan {
    pub buffers: Vec<(String, u64)>,
}

impl ScratchPlan {
    pub fn total(&self) -> u64 {
        self.buffers.iter().map(|b| b.1).sum()
    }
}

/// Engine-owned control addresses every program needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ControlAddrs {
    /// The step control block (`SpkStepCtl`).
    pub ctl: Dev,
    /// The active-slot record (`SpkSlotView`).
    pub slot: Dev,
    /// u32 token ids of the current prefill pass.
    pub ids: Dev,
    /// The 16-byte (two little-endian u64 words) checkpoint bitmap of the current prefill pass.
    pub checkpoint_bitmap: Dev,
    /// Staging for GDP checkpoints emitted by prefill (one ring-entry-sized record per set bit).
    pub checkpoint_out: Dev,
}

/// Scratch allocated according to a `ScratchPlan`, plus the control addresses.
#[derive(Debug, Clone, Default)]
pub struct ScratchMap {
    pub buffers: HashMap<String, Buf>,
    pub control: ControlAddrs,
}

impl ScratchMap {
    pub fn get(&self, name: &str) -> Result<Dev, ArchError> {
        self.buffers.get(name).map(|b| b.dev).ok_or_else(|| ArchError::Unsupported(format!("scratch buffer {name} missing")))
    }
}

/// Where a bound program leaves its results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramOutputs {
    /// f32 `[rows, vocab]` logits of the last full-head evaluation.
    pub logits: Dev,
    /// u32 `[rows]` tokens sampled by K14 — or written by the host before a `DraftOnly` part.
    pub sampled: Dev,
}

pub trait ModelArch: Send + Sync + 'static {
    fn id(&self) -> ArchId;
    fn spec(&self) -> &ArchSpec;
    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq>;
    fn state_geometry(&self) -> StateGeometry;
    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan;
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError>;
}

pub trait BoundArch: Send {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError>;
    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError>;
    /// The first token, after the last prefill pass `rows` (M0 addition, extended in M2): K14
    /// takes it from the logits of the pass's last row (their argmax) — or, with `first.sample`
    /// unset, the host sampled it and wrote it to the id buffer at index `rows.len` — then the
    /// drafter's pass over the rows (`rows.mtp`), K14 verification of the one row, and the first
    /// drafts.
    fn emit_first(&self, rows: PrefillRows, first: FirstToken, sink: &mut dyn Backend) -> Result<(), ArchError>;
    fn outputs(&self) -> ProgramOutputs;
    /// Turns the Q2 screen on for later `HeadMode::Screen` steps, with its margin and candidate
    /// cap. False when the artifact has no screen or scratch has no room for `cap` candidates.
    fn enable_screen(&mut self, margin: f32, cap: u32) -> bool {
        let _ = (margin, cap);
        false
    }
    /// Turns on the screen of the drafter's head (lever L1, `reference::k13::draft_screen`) for
    /// later drafts, with its margin and candidate cap. The program may build what it needs for
    /// it through `backend` (a copy derived from tensors it holds); called once, before the first
    /// step. False when it has no drafter, no Q2 screen to derive the copy from, or no room for
    /// `cap` candidates. The emitted tokens never depend on it: a draft is only a proposal.
    fn enable_draft_screen(&mut self, backend: &mut dyn Backend, margin: f32, cap: u32) -> Result<bool, ArchError> {
        let _ = (backend, margin, cap);
        Ok(false)
    }
    /// Dual stream (ADR-013 §3): steps fork the backend around the launches of each block that
    /// may run beside its mixer (`Backend::fork`, `lane`, `join`). Called once, before the first
    /// step. False when the program has no such blocks. The values computed never depend on it.
    fn enable_dual_stream(&mut self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_bitmap_positions() {
        // A pass starting at 0: bit 0 ↔ 64, bit 2 ↔ 192.
        assert_eq!(GridBitmap(0b101).positions(0), vec![64, 192]);
        // A pass starting exactly on the grid excludes its start.
        assert_eq!(GridBitmap(1).positions(128), vec![192]);
        assert_eq!(GridBitmap(1).positions(100), vec![128]);
    }
}

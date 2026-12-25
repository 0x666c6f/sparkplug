//! `ModelArch`: an architecture is a program over kernel families (ARCHITECTURE.md §3.2).
use std::collections::HashMap;

use crate::backend::{Backend, Buf, Dev, ExpertRing};
use crate::backend_v3::V3Op;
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
    /// The most drafts the artifact's MTP drafter makes for a window; 0 without one.
    pub max_k: u8,
    /// The most drafts a window holds, whoever drafts them: the MTP drafter, or the host
    /// (`engine::HostDrafter`). At least `max_k`; the state ring has room for its windows.
    pub max_window_k: u8,
    pub bos: TokenId,
    pub eos: TokenId,
    pub dialect: ChatDialect,
}

/// The windows a step runs: up to `max_k` drafts behind the request's last token, over a state
/// ring of `ring_entries` entries (ARCHITECTURE.md §9.3, docs/V2_SPEC_TREE.md §7.1).
///
/// Row `r` of a window writes ring entry `(ring_base + 1 + r) mod ring_entries`, and the entry at
/// `ring_base` — the state before the window, where a refused row's successor resumes — has to
/// outlive every row of it: `ring_entries ≥ rows + 1 = max_k + 2`. A longer ring costs one more GDP
/// state per slot per entry and nothing else. The step control block holds a window of at most
/// [`WindowLimits::MAX_ROWS`] rows (`window_ids`, `emit_ids`, `cand_count`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowLimits {
    pub max_k: u8,
    pub ring_entries: u8,
}

impl WindowLimits {
    /// The rows of a window at most: `SpkStepCtl::window_ids`.
    pub const MAX_ROWS: u32 = 8;
    /// Version 1's windows: two MTP drafts over four ring entries.
    pub const V1: WindowLimits = WindowLimits { max_k: 2, ring_entries: 4 };

    /// Windows of up to `max_k` drafts over the shortest ring that holds them, and no shorter
    /// than version 1's.
    pub fn for_k(max_k: u8) -> Result<WindowLimits, ArchError> {
        let ring = (max_k as u32 + 2).clamp(Self::V1.ring_entries as u32, u8::MAX as u32) as u8;
        Self::with_ring(max_k, ring)
    }

    /// Windows of up to `max_k` drafts over a ring of `ring_entries` entries.
    pub fn with_ring(max_k: u8, ring_entries: u8) -> Result<WindowLimits, ArchError> {
        let rows = max_k as u32 + 1;
        if rows > Self::MAX_ROWS {
            return Err(ArchError::Unsupported(format!("windows of {rows} rows (at most {})", Self::MAX_ROWS)));
        }
        if (ring_entries as u32) < rows + 1 {
            return Err(ArchError::Unsupported(format!("a state ring of {ring_entries} entries for windows of {rows} rows (at least {})", rows + 1)));
        }
        Ok(WindowLimits { max_k, ring_entries })
    }

    /// The rows of the largest window.
    pub fn rows(&self) -> u32 {
        self.max_k as u32 + 1
    }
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
    /// Entries of the program: the decoding slots it advances together, entry `b` through control
    /// block and slot record `b` of `ControlAddrs`. Its rows are `entries` windows, one after the
    /// other.
    pub entries: u8,
    /// Drafts verified by this step: an entry's window has `1 + k` rows.
    pub k: u8,
    pub head: HeadMode,
    pub part: StepPart,
    pub drafter: Drafter,
}

impl StepShape {
    /// The shape that stands for all those with this one's program. A part of a step does not read every field, and
    /// one that it does not read has the same value here whatever it was. The engine captures one graph for each.
    ///
    /// This holds [`BoundArch::emit_step`] to it: a program that comes to read one of these fields needs it kept here
    /// (`sparkplug-models`, tests/step_graphs.rs).
    pub fn program(self) -> StepShape {
        match self.part {
            StepPart::Whole => self,
            // The trunk leaves a fused drafter its taps, however many drafts that makes of them later.
            StepPart::TargetOnly if self.drafter == Drafter::Off => self,
            StepPart::TargetOnly => StepShape { drafter: Drafter::Track, ..self },
            StepPart::HeadOnly => StepShape { drafter: Drafter::Off, ..self },
            // The host's tokens are there, and nobody asks which head they came from.
            StepPart::DraftOnly => StepShape { head: HeadMode::Full, ..self },
        }
    }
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

/// One segment of a prefill pass over `len` positions starting at `start`. Prefill ends before the prompt's last
/// token: that token is row 0 of the request's first decode step, which samples the first token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillRows {
    pub start: Position,
    pub len: u32,
    pub checkpoints: GridBitmap,
    /// Ring entry holding the state before the pass, and the entry receiving the state after it.
    pub ring_in: u32,
    pub ring_out: u32,
    /// Also write the MTP block's KV rows and indexer keys. Each hidden row pairs
    /// with the next id of this prompt, including at the end of a segment.
    pub mtp: bool,
}

/// Rows of a prefill pass that take a picture's vectors in place of their ids' embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureRows {
    /// The first of them, counted over the whole pass.
    pub first: u32,
    pub rows: u32,
    /// `[rows, d_model]` in BF16.
    pub from: Dev,
}

/// The pictures of a pass (docs/P6_VISION_GPU.md §6.2); none by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassPictures<'a> {
    /// The numbers 0, 1, 2, … as u32, at least as many as any [`PictureRows`] has rows: the ids by which K01 takes
    /// them out of `from`.
    pub counting: Dev,
    /// Rows of the trunk's input.
    pub trunk: &'a [PictureRows],
    /// Rows whose successor the drafter reads from a picture. Each lies within one prompt of the pass.
    pub drafter: &'a [PictureRows],
}

/// A single traversal of the weights. Token ids and activation rows are consecutive in
/// segment order. Each segment has its own slot record, bitmap and absolute KV positions.
/// Only the first decode step consumes the final prompt token and produces logits.
#[derive(Clone, Copy, Debug)]
pub struct PrefillPass<'a> {
    prompts: &'a [PrefillRows],
    rows: u32,
    entry: usize,
    pictures: PassPictures<'a>,
}

/// Offsets into the packed activations, slot records and checkpoint staging, respectively.
#[derive(Clone, Copy, Debug)]
pub struct PrefillSegment {
    pub prompt: PrefillRows,
    pub first: u32,
    pub entry: usize,
    pub record: usize,
}

/// The parts `first .. end` of a prefill pass that is cut into `of` between blocks of the trunk
/// ([`BoundArch::emit_prefill_parts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassParts {
    pub first: u32,
    pub end: u32,
    pub of: u32,
}

impl PassParts {
    /// The whole pass.
    pub fn all(self) -> bool {
        self.first == 0 && self.end == self.of
    }
}

impl PrefillSegment {
    pub fn slot(self, control: &ControlAddrs) -> Dev {
        control.slot + (self.entry * crate::backend::SpkSlotView::BYTES) as u64
    }
}

impl<'a> PrefillPass<'a> {
    pub fn new(prompts: &'a [PrefillRows]) -> Result<Self, ArchError> {
        if prompts.is_empty() || prompts.iter().any(|p| p.len == 0) {
            return Err(ArchError::Unsupported("empty prefill pass or segment".into()));
        }
        let rows = prompts.iter().try_fold(0u32, |n, p| n.checked_add(p.len)).ok_or_else(|| ArchError::Unsupported("prefill row count overflow".into()))?;
        Ok(Self { prompts, rows, entry: 0, pictures: PassPictures::default() })
    }

    /// The same pass with rows of pictures in it. Only for a program that [takes them](BoundArch::takes_pictures).
    pub fn with_pictures(self, pictures: PassPictures<'a>) -> Self {
        Self { pictures, ..self }
    }

    pub fn pictures(self) -> PassPictures<'a> {
        self.pictures
    }

    pub fn rows(self) -> u32 {
        self.rows
    }

    pub fn prompts(self) -> &'a [PrefillRows] {
        self.prompts
    }

    /// Consecutive segments that track the drafter share its projections too. Each
    /// run uses scratch from row zero and the original slot records. The returned
    /// offset selects its hidden rows, successor ids and drafter's picture rows in the parent pass.
    pub fn mtp_runs(self) -> impl Iterator<Item = (u32, Self)> + 'a {
        let (mut first, mut entry) = (0, self.entry);
        self.prompts.chunk_by(|a, b| a.mtp == b.mtp).filter_map(move |prompts| {
            let rows = prompts.iter().map(|p| p.len).sum::<u32>();
            let run = Self { prompts, rows, entry, pictures: PassPictures { trunk: &[], ..self.pictures } };
            let offset = first;
            first += rows;
            entry += prompts.len();
            prompts[0].mtp.then_some((offset, run))
        })
    }

    pub fn segments(self) -> impl Iterator<Item = PrefillSegment> + Clone + 'a {
        let (mut first, mut record) = (0, 0);
        self.prompts.iter().enumerate().map(move |(i, &prompt)| {
            let segment = PrefillSegment { prompt, first, entry: self.entry + i, record };
            first += prompt.len;
            record += prompt.checkpoints.count() as usize;
            segment
        })
    }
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
    /// Rows of one entry's window.
    pub max_step_rows: u32,
    /// Entries of a step program.
    pub max_step_entries: u32,
    /// Rows of a step program, the windows of all its entries together (`Backend::max_program_rows`).
    pub max_program_rows: u32,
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

/// A class of dense matrices of a trunk that K04 can compute on the FP8 tensor core in a prefill pass
/// (`--prefill-fp8`, CUDA_KERNELS.md K04 "The FP8 path"): the nine whose time alone the path shortens by 15% or
/// more. A matrix of fewer than 1,024 rows is in no class: the path loses on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fp8Class {
    GdpWqkvGate,
    GdpOProj,
    MlpW1,
    MlpW2,
    DsaQkvProj,
    DsaOProj,
    MoeLatentUp,
    MoeSharedW1,
    MoeSharedW2,
}

impl Fp8Class {
    pub const ALL: [Fp8Class; 9] = [
        Fp8Class::GdpWqkvGate,
        Fp8Class::GdpOProj,
        Fp8Class::MlpW1,
        Fp8Class::MlpW2,
        Fp8Class::DsaQkvProj,
        Fp8Class::DsaOProj,
        Fp8Class::MoeLatentUp,
        Fp8Class::MoeSharedW1,
        Fp8Class::MoeSharedW2,
    ];
    /// The classes whose matrices the production recipe stores as MXFP8_T16, the tensor core's own format.
    pub const COPY_FREE: [Fp8Class; 3] = [Fp8Class::DsaQkvProj, Fp8Class::DsaOProj, Fp8Class::MoeLatentUp];

    pub fn name(self) -> &'static str {
        match self {
            Fp8Class::GdpWqkvGate => "gdp.wqkv_gate",
            Fp8Class::GdpOProj => "gdp.o_proj",
            Fp8Class::MlpW1 => "mlp.w1",
            Fp8Class::MlpW2 => "mlp.w2",
            Fp8Class::DsaQkvProj => "dsa.qkv_proj",
            Fp8Class::DsaOProj => "dsa.o_proj",
            Fp8Class::MoeLatentUp => "moe.latent_up",
            Fp8Class::MoeSharedW1 => "moe.shared.w1",
            Fp8Class::MoeSharedW2 => "moe.shared.w2",
        }
    }
}

/// The classes of matrices a prefill pass computes on the FP8 tensor core (`--prefill-fp8`); none by default.
///
/// **Lossy.** With a class in the set, a prefill pass rounds the activations of the class's
/// matrices to E4M3, three bits of mantissa: its rows are not the rows of decode steps over the same tokens, and
/// invariant I8 and the kernels' parity bound do not hold for those matrices (ARCHITECTURE.md §7.2,
/// CUDA_KERNELS.md §6.1). Decode steps, and everything else of a pass, are computed as without the set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrefillFp8(u16);

impl PrefillFp8 {
    pub const NONE: PrefillFp8 = PrefillFp8(0);

    pub fn of(classes: &[Fp8Class]) -> PrefillFp8 {
        PrefillFp8(classes.iter().fold(0, |set, &c| set | 1 << c as u8))
    }
    pub fn all() -> PrefillFp8 {
        Self::of(&Fp8Class::ALL)
    }
    pub fn copy_free() -> PrefillFp8 {
        Self::of(&Fp8Class::COPY_FREE)
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn contains(self, class: Fp8Class) -> bool {
        self.0 & 1 << class as u8 != 0
    }
    pub fn classes(self) -> impl Iterator<Item = Fp8Class> {
        Fp8Class::ALL.into_iter().filter(move |&c| self.contains(c))
    }
    /// The classes of both sets.
    pub fn and(self, other: PrefillFp8) -> PrefillFp8 {
        PrefillFp8(self.0 & other.0)
    }
}

/// `off`, or the classes' names with commas between them, in the order of [`Fp8Class::ALL`].
impl std::fmt::Display for PrefillFp8 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("off");
        }
        f.write_str(&self.classes().map(Fp8Class::name).collect::<Vec<_>>().join(","))
    }
}

/// `off` (or nothing), or names with commas between them: a class's, `all` for the nine, `copy-free` for the
/// three the production recipe stores as MXFP8.
impl std::str::FromStr for PrefillFp8 {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim();
        if s.is_empty() || s == "off" {
            return Ok(PrefillFp8::NONE);
        }
        s.split(',').map(str::trim).try_fold(PrefillFp8::NONE, |set, name| {
            let more = match name {
                "all" => PrefillFp8::all(),
                "copy-free" => PrefillFp8::copy_free(),
                _ => match Fp8Class::ALL.into_iter().find(|c| c.name() == name) {
                    Some(class) => PrefillFp8::of(&[class]),
                    None => {
                        let names = Fp8Class::ALL.map(Fp8Class::name).join(", ");
                        return Err(format!("`{name}` is no class of matrices: off, all, copy-free, or of {names}"));
                    }
                },
            };
            Ok(PrefillFp8(set.0 | more.0))
        })
    }
}

/// The scratch buffer of K04's FP8 path in a [`ScratchPlan`]: the activations of one call as operands.
pub const FP8_SCRATCH: &str = "fp8_x";

/// Engine-owned control addresses every program needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ControlAddrs {
    /// The step control blocks (`SpkStepCtl`), one per entry of a step program.
    pub ctl: Dev,
    /// The slot records (`SpkSlotView`), one per step entry or prefill segment.
    pub slot: Dev,
    /// Consecutive u32 ids. For MTP, one extra id on a single segment, or a second
    /// array of per-row successors after the packed ids on multiple segments.
    pub ids: Dev,
    /// One 16-byte little-endian checkpoint bitmap per prefill segment.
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
    /// f32 `[rows, vocab]` logits of the last full-head evaluation, over the rows of all entries.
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
    /// Shrinks a plan for `limits` to what K07's ring needs (`Backend::expert_ring`) in place of the
    /// hidden activations of every route of a prefill pass. Without effect when the ring does not take
    /// the architecture's experts.
    fn plan_for_ring(&self, plan: &mut ScratchPlan, limits: &Limits, ring: ExpertRing) {
        let _ = (plan, limits, ring);
    }
    /// Adds to a plan for `limits` the scratch [`FP8_SCRATCH`] that K04's FP8 path needs for `classes`
    /// ([`SpkLinearArgs::fp8_operand_bytes`](crate::backend::SpkLinearArgs::fp8_operand_bytes) of the widest
    /// matrix among them, for the rows of a prefill pass). Without effect when the architecture has none of the
    /// classes.
    fn plan_for_fp8(&self, plan: &mut ScratchPlan, limits: &Limits, classes: PrefillFp8) {
        let _ = (plan, limits, classes);
    }
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId) -> Result<Box<dyn BoundArch>, ArchError>;
    /// Whether every row of the recurrent state stands where its position says, as in a ring of the K and V
    /// of layers with a window. A refused draft then leaves nothing to put back, and the state ring has one
    /// entry. Any other state needs an entry for each row of a window and one for the state before it
    /// ([`WindowLimits`]).
    fn state_by_position(&self) -> bool {
        false
    }
    /// Whether the program launches the dense GQA families K15 and K16 ([`Backend::launch_dense`]),
    /// which a backend has only if [`Backend::has_dense_kernels`] says so.
    fn needs_dense_kernels(&self) -> bool {
        false
    }
    /// Whether every kernel of the program that reaches a slot's KV rows does it through the slot's page table
    /// where the slot record has one ([`SpkSlotView::page_table`](crate::backend::SpkSlotView::page_table)). An
    /// engine whose slots share a pool of pages opens for no other architecture.
    fn reads_page_tables(&self) -> bool {
        false
    }
    /// The most slots one step program of this architecture advances (`StepShape::entries`); the
    /// engine forms no larger one, whatever the backend takes (`DeviceCaps::step_entries`). One that
    /// says nothing gets one slot at a time, because a program that overlooks `entries` would leave
    /// the other slots whatever its scratch held.
    fn max_step_entries(&self) -> u32 {
        1
    }
    /// The operations of [`crate::backend_v3`] the program launches. An engine does not open on a
    /// backend that lacks one ([`Backend::supports_v3`]).
    fn needs_v3(&self) -> Vec<V3Op> {
        vec![]
    }
}

pub trait BoundArch: Send {
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError>;
    /// Only programs that isolate every segment in their stateful kernels opt in.
    fn packs_prefill(&self) -> bool {
        false
    }
    /// Whether a prefill pass puts the rows of [`PrefillPass::pictures`] where they belong.
    fn takes_pictures(&self) -> bool {
        false
    }
    fn emit_prefill_pass(&self, pass: PrefillPass<'_>, sink: &mut dyn Backend) -> Result<(), ArchError> {
        match pass.prompts() {
            &[rows] => self.emit_prefill(rows, sink),
            _ => Err(ArchError::Unsupported("packed prefill".into())),
        }
    }
    /// The most parts that a prefill pass can be cut into, with step programs of other slots between them; 1: none
    /// can. A cut lies between two blocks of the trunk, so the rows of the pass go through the same launches.
    fn prefill_parts(&self) -> u32 {
        1
    }
    /// Some parts of what [`BoundArch::emit_prefill_pass`] launches for `pass`. They have to come in order, each once.
    /// Between two calls the engine may run step programs of slots that are not in the pass, and nothing else that
    /// launches; before each call it places the slot records of the pass again. Ids, bitmaps and the staging records
    /// of the checkpoints stay as they are from the first part to the last.
    fn emit_prefill_parts(&self, pass: PrefillPass<'_>, parts: PassParts, sink: &mut dyn Backend) -> Result<(), ArchError> {
        match parts.all() {
            true => self.emit_prefill_pass(pass, sink),
            false => Err(ArchError::Unsupported("a prefill pass in parts".into())),
        }
    }
    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError>;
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
    /// Sampled drafts ([`crate::sampled_drafts`]): later programs draw the draft of an entry whose
    /// control block names draft records, and K14 samples the row behind such a draft by the residual
    /// rule; an entry without records runs as before. Called once, after the screens are on and before
    /// the first step. False when the program has no drafter, or one of its two heads has no screen.
    fn enable_sampled_drafts(&mut self) -> bool {
        false
    }
    /// The drafter's passes `j ≥ 1` attend to what its pass 0 selected and to the drafts since
    /// (`SPK_DSA_EXTEND`), instead of running their own indexer. Called once, before the first
    /// step. False when the program has no such drafter. A context of more than the indexer's top-k
    /// may get other drafts; the emitted tokens never depend on it.
    fn reuse_draft_selection(&mut self) -> bool {
        false
    }
    /// Dual stream (ADR-013 §3): steps fork the backend around the launches of each block that
    /// may run beside its mixer (`Backend::fork`, `lane`, `join`). Called once, before the first
    /// step. False when the program has no such blocks. The values computed never depend on it.
    fn enable_dual_stream(&mut self) -> bool {
        false
    }
    /// K04's FP8 path for the prefill passes that follow (`--prefill-fp8`): the calls over the matrices of
    /// `classes` carry [`SPK_LINEAR_FP8`](crate::backend::SPK_LINEAR_FP8). Called once, before the first launch,
    /// and only when the backend has taken the scratch ([`Backend::prefill_fp8`]). Returns the classes the
    /// program has matrices of and now marks: none when it was bound without [`FP8_SCRATCH`].
    /// **The rows of a prefill pass depend on it**: see [`PrefillFp8`].
    fn enable_prefill_fp8(&mut self, classes: PrefillFp8) -> PrefillFp8 {
        let _ = classes;
        PrefillFp8::NONE
    }
    /// Packs the scales of the program's MXFP4 experts where they are (`Backend::s2_pack`): K08 then
    /// reads 4% fewer bytes of an expert, and computes the same bits. Called once, before the first
    /// launch, and only when the weights are copies of the engine's own
    /// ([`Residency::Device`](crate::weights::Residency)): it writes into them.
    fn pack_scales(&mut self, backend: &mut dyn Backend) -> Result<PackedScales, ArchError> {
        let _ = backend;
        Ok(PackedScales::default())
    }
    /// Stores W2 of the program's experts by column where they are (`Backend::w2_columns`), if the trunk has them in
    /// MXFP4: K08 then leaves out what a zero multiplies, and computes the same bits. Called once, after
    /// [`BoundArch::pack_scales`], whose tensors it leaves alone, and like that only before the first launch and
    /// when the weights are copies of the engine's own.
    fn store_w2_columns(&mut self, backend: &mut dyn Backend) -> Result<W2Columns, ArchError> {
        let _ = backend;
        Ok(W2Columns::default())
    }
}

/// What [`BoundArch::pack_scales`] found and did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PackedScales {
    /// Tensors of MXFP4 experts the backend looked at, and those whose scales are packed now. The
    /// others stay as they were loaded.
    pub tensors: u32,
    pub packed: u32,
    /// The experts of all of them, and their rows of W1 and of W2 that keep the original exponents.
    pub experts: u64,
    pub w1_far: u64,
    pub w2_far: u64,
    /// The most such rows of W1 in one expert.
    pub most_w1_far: u32,
}

/// What [`BoundArch::store_w2_columns`] found and did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct W2Columns {
    /// Tensors of MXFP4 experts the backend looked at, and those whose W2 is by column now. The others stay by row.
    pub tensors: u32,
    pub stored: u32,
    /// The experts of all of them, their rows of W2 with exponents too far apart to pack, and the tiles of
    /// 256 rows that are not packed because they have many of those.
    pub experts: u64,
    pub far_rows: u64,
    pub crowded: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_and_drafter_runs_keep_their_slot_offsets() {
        let row = PrefillRows { start: 17, len: 50, checkpoints: GridBitmap(1), ring_in: 0, ring_out: 1, mtp: true };
        let skip = PrefillRows { start: 0, len: 7, checkpoints: GridBitmap(0), mtp: false, ..row };
        let prompts = [skip, row, row, skip, row];
        let pass = PrefillPass::new(&prompts).unwrap();
        assert_eq!(pass.rows(), 164);
        let offsets = pass.segments().map(|s| (s.first, s.entry, s.record)).collect::<Vec<_>>();
        assert_eq!(offsets, [(0, 0, 0), (7, 1, 0), (57, 2, 1), (107, 3, 2), (114, 4, 2)]);
        let runs = pass.mtp_runs().map(|(first, r)| (first, r.rows(), r.segments().next().unwrap().entry)).collect::<Vec<_>>();
        assert_eq!(runs, [(7, 100, 1), (114, 50, 4)]);
        assert!(PrefillPass::new(&[]).is_err());
        assert!(PrefillPass::new(&[row, PrefillRows { len: 0, ..row }]).is_err());
    }

    #[test]
    fn grid_bitmap_positions() {
        // A pass starting at 0: bit 0 ↔ 64, bit 2 ↔ 192.
        assert_eq!(GridBitmap(0b101).positions(0), vec![64, 192]);
        // A pass starting exactly on the grid excludes its start.
        assert_eq!(GridBitmap(1).positions(128), vec![192]);
        assert_eq!(GridBitmap(1).positions(100), vec![128]);
    }

    #[test]
    fn a_window_needs_one_ring_entry_more_than_it_has_rows() {
        assert_eq!(WindowLimits::for_k(2).unwrap(), WindowLimits::V1);
        assert_eq!(WindowLimits::for_k(0).unwrap(), WindowLimits { max_k: 0, ring_entries: 4 });
        assert_eq!(WindowLimits::for_k(7).unwrap(), WindowLimits { max_k: 7, ring_entries: 9 });
        assert_eq!(WindowLimits::with_ring(5, 7).unwrap().rows(), 6);
        assert!(WindowLimits::with_ring(5, 6).is_err(), "row 5 would overwrite the entry the window started from");
        assert!(WindowLimits::with_ring(3, 255).is_ok(), "a longer ring only costs memory");
        assert!(WindowLimits::for_k(8).is_err(), "nine rows do not fit the step control block");
        assert!(WindowLimits::for_k(u8::MAX).is_err());
    }
}

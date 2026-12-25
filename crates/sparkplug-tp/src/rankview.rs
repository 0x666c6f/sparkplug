//! Rank views of NemoChonk-Nano-95B-A7B for two ranks (ADR-009 "Decision details: the split"):
//! which bytes of which tensor a rank reads, which both read, where the partial sums meet, and
//! what that costs each rank in resident memory and in streamed bytes per step.
//!
//! Megatron-style stacks call this a *sharding plan*. Here nothing is cut out of the artifact —
//! both ranks map the same complete `.splug` file — so the repository's word is **rank view**
//! (GLOSSARY.md): a function of geometry. This module is that function, written down once, so
//! that both ranks derive the same answer ([`Plan::digest`]) and so that the byte figures of
//! ADR-009 are recomputed from the tensor table of WEIGHT_FORMAT.md §8.4 instead of copied.
//!
//! A matrix `y = W·x`, `W[N, K]`, is cut in one of two ways:
//!
//! - [`Split::Rows`] — by output rows, whole 16-row tiles. One rank computes a row in one sum:
//!   nothing is added across the link and the row equals TP = 1 bit for bit. Megatron's
//!   `ColumnParallelLinear`; ADR-009's "row split".
//! - [`Split::Columns`] — by input columns, the first or second half of each tile's lines.
//!   Each rank holds a partial sum of every row and the halves meet in an all-reduce.
//!   Megatron's `RowParallelLinear`; ADR-009's "column split".
//!
//! Bytes are counted twice ([`View`]): the bytes a rank's kernels use, and the whole 128-byte
//! lines those bytes lie in, because the memory system of the GB10 charges per line
//! (CUDA_KERNELS.md §1.2 rule 10). The two differ wherever a half is not a whole number of
//! lines; the routed experts' `S2` scale plane is the case that matters.
use crate::projection::{self, LinkModel};
use std::ops::Range;

/// Ranks of a plan. ADR-009 plans two and no other world.
pub const RANKS: usize = 2;
/// What the memory system charges for: a load of part of a line costs like the line.
pub const LINE: u64 = 128;
/// Output rows of a tile of the tiled formats (WEIGHT_FORMAT.md §6.2).
pub const TILE_ROWS: u32 = 16;
/// `(token, logit)` candidates a rank contributes per row to the head merge (ADR-009).
pub const CANDIDATES: u32 = 64;
/// Candidate tiles the rescore reads per row (CUDA_KERNELS.md §4.2, an assumption there).
pub const RESCORE_TILES: u32 = 40;
/// Distinct routed experts of a draft step: one row, ten unpruned routes (CUDA_KERNELS.md K08).
pub const DRAFT_EXPERTS: u32 = 10;
/// Draft acceptance of SPEC.md §4.3 (57.14 %): a K = 2 step yields `1 + 2 · 0.5714` tokens.
pub const ACCEPTANCE: f64 = 0.5714;
/// `file_bytes` of the reference artifact (WEIGHT_FORMAT.md §8.4, `[TOOL]`).
pub const ARTIFACT_FILE_BYTES: u64 = 31_794_925_568;
/// Metadata blobs and alignment padding of the reference artifact (WEIGHT_FORMAT.md §8.4).
pub const ARTIFACT_METADATA_BYTES: u64 = 36_769_144;
pub const ARTIFACT_PADDING_BYTES: u64 = 3_318_986;

/// The numbers of the model a rank view depends on (`params.json`; SPEC.md §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub d_model: u32,
    pub vocab: u32,
    /// One character per sublayer: `M` GDP mixer, `*` DSA mixer, `-` dense MLP, `E` latent MoE.
    pub pattern: &'static str,
    pub gdp_heads: u32,
    pub gdp_key_dim: u32,
    pub gdp_value_dim: u32,
    pub gdp_householder: u32,
    pub gdp_conv_kernel: u32,
    pub dsa_query_heads: u32,
    pub dsa_head_dim: u32,
    /// Width of the single key head and of the single value head.
    pub dsa_kv_dim: u32,
    pub dsa_indexer_heads: u32,
    pub dsa_indexer_dim: u32,
    pub dsa_top_k: u32,
    pub moe_experts: u32,
    pub moe_top_k: u32,
    pub moe_latent: u32,
    pub moe_hidden: u32,
    pub mlp_hidden: u32,
    pub shortlist_rows: u32,
}

impl Geometry {
    /// NemoChonk-Nano-95B-A7B ("Mistral 5 Nano").
    pub const NEMOCHONK_NANO: Geometry = Geometry {
        d_model: 3_072,
        vocab: 262_144,
        pattern: "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        gdp_heads: 24,
        gdp_key_dim: 128,
        gdp_value_dim: 64,
        gdp_householder: 3,
        gdp_conv_kernel: 4,
        dsa_query_heads: 16,
        dsa_head_dim: 256,
        dsa_kv_dim: 256,
        dsa_indexer_heads: 4,
        dsa_indexer_dim: 128,
        dsa_top_k: 2_048,
        moe_experts: 512,
        moe_top_k: 10,
        moe_latent: 768,
        moe_hidden: 4_096,
        mlp_hidden: 12_288,
        shortlist_rows: 44_800,
    };

    /// The tiny fixture of `sparkplug-format`, which the engine's tests run on a CPU: every kind
    /// of tensor and sublayer of the model above, small.
    pub const TINY_FIXTURE: Geometry = Geometry {
        d_model: 64,
        vocab: 512,
        pattern: "M-*E",
        gdp_heads: 4,
        gdp_key_dim: 16,
        gdp_value_dim: 8,
        gdp_householder: 3,
        gdp_conv_kernel: 4,
        dsa_query_heads: 2,
        dsa_head_dim: 32,
        dsa_kv_dim: 32,
        dsa_indexer_heads: 2,
        dsa_indexer_dim: 16,
        dsa_top_k: 16,
        moe_experts: 8,
        moe_top_k: 2,
        moe_latent: 64,
        moe_hidden: 128,
        mlp_hidden: 128,
        shortlist_rows: 256,
    };

    /// The blocks of the trunk, in order.
    pub fn blocks(&self) -> Vec<Block> {
        let mut blocks: Vec<Block> = Vec::new();
        for c in self.pattern.chars() {
            match c {
                'M' | '*' => blocks.push(Block { index: blocks.len() as u32, mixer: if c == 'M' { Mixer::Gdp } else { Mixer::Dsa }, ffn: Ffn::None }),
                '-' | 'E' => {
                    let last = blocks.last_mut().expect("a feed-forward sublayer follows a mixer");
                    assert_eq!(last.ffn, Ffn::None, "one feed-forward sublayer per block");
                    last.ffn = if c == '-' { Ffn::DenseMlp } else { Ffn::LatentMoe };
                }
                other => panic!("unknown sublayer {other:?} in the pattern"),
            }
        }
        blocks
    }

    fn count(&self, which: impl Fn(&Block) -> bool) -> u32 {
        self.blocks().iter().filter(|b| which(b)).count() as u32
    }
    pub fn gdp_mixers(&self) -> u32 {
        self.count(|b| b.mixer == Mixer::Gdp)
    }
    pub fn dsa_mixers(&self) -> u32 {
        self.count(|b| b.mixer == Mixer::Dsa)
    }
    pub fn latent_moes(&self) -> u32 {
        self.count(|b| b.ffn == Ffn::LatentMoe)
    }
    pub fn dense_mlps(&self) -> u32 {
        self.count(|b| b.ffn == Ffn::DenseMlp)
    }

    /// Rows of `gdp.wqkv_gate` by part: q, k, v, gate. Head-major inside each part.
    pub fn gdp_parts(&self) -> [u32; 4] {
        let (h, r) = (self.gdp_heads, self.gdp_householder);
        [h * self.gdp_key_dim, h * r * self.gdp_key_dim, h * r * self.gdp_value_dim, h * self.gdp_value_dim]
    }

    /// Bytes of one mixer's recurrent GDP state: `[heads, value, key]` FP32.
    pub fn gdp_recurrent_bytes(&self) -> u64 {
        self.gdp_heads as u64 * self.gdp_value_dim as u64 * self.gdp_key_dim as u64 * 4
    }

    /// Bytes of one mixer's convolution window: the q, k and v rows, `kernel − 1` taps, BF16.
    pub fn gdp_conv_bytes(&self) -> u64 {
        let [q, k, v, _] = self.gdp_parts();
        (q + k + v) as u64 * (self.gdp_conv_kernel as u64 - 1) * 2
    }

    /// Bytes of one KV row of one DSA mixer: key and value as E4M3 codes, each with one FP32
    /// scale per 128 values: four scales for the 256 values of NemoChonk-Nano (CUDA_KERNELS.md K11).
    pub fn kv_row_bytes(&self) -> u64 {
        2 * (self.dsa_kv_dim as u64 + 4 * self.dsa_kv_dim.div_ceil(128) as u64)
    }

    /// Bytes of one indexer key of one DSA mixer: FP8 codes and one FP32 scale.
    pub fn indexer_key_bytes(&self) -> u64 {
        self.dsa_indexer_dim as u64 + 4
    }
}

/// What mixes the positions of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Dsa,
}

/// The feed-forward sublayer of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    DenseMlp,
    LatentMoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub index: u32,
    pub mixer: Mixer,
    pub ffn: Ffn,
}

/// Tensor formats of WEIGHT_FORMAT.md §6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    RawBf16,
    RawF32,
    RawU32,
    Int4G32T16,
    Mxfp8T16,
    W25Q2,
    Mxfp4,
    Q2Codes,
    Q2Params,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    Trunk,
    Experts,
    Head,
    Embed,
    Mtp,
}

/// When a decode step reads a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Read {
    /// Widened once at load into derived constants (WEIGHT_FORMAT.md §6.1); no step streams it.
    Load,
    /// A few rows per step, by token id (K01); not in the ledger of CUDA_KERNELS.md §4.2.
    Gather,
    /// Streamed once per step by the trunk, whatever the number of rows.
    Trunk,
    /// One record per distinct routed expert of the step.
    Experts,
    /// The full head: streamed at [`Head::Full`], rescored by candidate tile at [`Head::Screen`].
    HeadFull,
    /// The Q2 screen: streamed at [`Head::Screen`].
    HeadScreen,
    /// Streamed once per draft step.
    Draft,
    /// [`DRAFT_EXPERTS`] records per draft step.
    DraftExperts,
}

/// The kernel family that streams a tensor: the rows of CUDA_KERNELS.md §4.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Constants,
    K03Linear,
    K05Router,
    K06Experts,
    K09Gdp,
    K11Indexer,
    K13Head,
    Drafter,
    State,
}

/// Where in a block (or in the step) the bytes are read: between which exchanges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Not part of a step.
    Constants,
    GdpMixer,
    DsaMixer,
    /// Router, `latent_down` and routed experts: they need the shortcut read only.
    MoeRouted,
    /// `latent_up`: after the latent exchange.
    MoeLatentUp,
    /// The shared expert: it needs the feed-forward read, hence the mixer's sum.
    MoeShared,
    Mlp,
    Head,
    DraftEagle,
    DraftMixer,
    DraftRouted,
    DraftLatentUp,
    DraftShared,
    DraftHead,
}

/// One contiguous run of output rows and who computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowRun {
    pub first: u32,
    pub rows: u32,
    /// Rows that stay on one rank together: the rows of a head, or one tile.
    pub unit: u32,
    /// Rank 0 takes the first half of the units and rank 1 the second; otherwise both ranks
    /// compute the run.
    pub halved: bool,
}

/// How the two ranks divide one tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Split {
    /// Both ranks read all of it.
    Both,
    /// By output rows: every row belongs to one rank (or, in a run that is not halved, to both).
    Rows(Vec<RowRun>),
    /// By input columns: rank 0 reads the first half of every tile's lines, rank 1 the second.
    Columns,
    /// A routed expert by its hidden dimension: half the rows of W1, half the columns of W2.
    Hidden,
    /// Whole experts: even ids on rank 0, odd ids on rank 1.
    ExpertsById,
    /// Whole experts: the distinct experts of a step in ascending id order, alternately.
    ExpertsBalanced,
}

/// How the routed experts are divided (the other tensors have one sensible answer each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeSplit {
    /// Tensor-parallel: every expert is cut along its hidden dimension. ADR-009's choice.
    Hidden,
    /// Expert-parallel by id. Rejected by ADR-009: binomial imbalance.
    ExpertsById,
    /// Expert-parallel over the step's own routes: possible because both ranks run the router.
    ExpertsBalanced,
}

/// What the exchanges of a step carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exchanges {
    /// As ADR-009 first had it: one sum for the update of a latent MoE, one row per slot in every
    /// exchange of a draft step. [`projection`] has these figures, and a [`Plan`] unless it is
    /// asked for the others.
    AsWritten,
    /// What [`crate::step`] found that a step needs to give the tokens of TP = 1:
    ///
    /// - the update of a latent MoE is **two** sums, `latent_up` and the shared expert. The engine
    ///   rounds the first to BF16 before it adds the second; a rank that gets one sum of both cannot;
    /// - the first draft step fuses and attends with every row of the window, because the engine does
    ///   so before the verification says which row counts.
    AsRun,
}

/// What one rank reads of a tensor, a record or a step, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct View {
    /// The bytes its kernels use.
    pub exact: u64,
    /// The whole 128-byte lines those bytes lie in.
    pub lines: u64,
}

/// One row of WEIGHT_FORMAT.md §8.4 and its rank view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub section: Section,
    pub role: &'static str,
    pub format: Format,
    /// Instances in the artifact: one per mixer or block that has the role.
    pub count: u32,
    /// Output rows `N`; records for the expert formats.
    pub rows: u32,
    /// Input columns `K`; 0 for the expert formats.
    pub cols: u32,
    /// Bytes of one instance.
    pub bytes: u64,
    pub read: Read,
    pub family: Family,
    pub stage: Stage,
    pub split: Split,
}

const fn ceil_line(bytes: u64) -> u64 {
    bytes.div_ceil(LINE) * LINE
}

/// Whole lines covered by byte ranges `(start, length)` given in ascending order of `start`.
fn line_bytes(ranges: impl IntoIterator<Item = (u64, u64)>) -> u64 {
    let (mut counted_to, mut lines) = (0u64, 0u64);
    for (start, len) in ranges {
        if len == 0 {
            continue;
        }
        let first = (start / LINE).max(counted_to);
        let end = (start + len).div_ceil(LINE);
        if end > first {
            lines += end - first;
            counted_to = end;
        }
    }
    lines * LINE
}

/// Planes of one tile as `(offset, bytes)`; a plane holds the groups in order (WEIGHT_FORMAT.md §6.3, §6.4).
fn tile_planes(format: Format, cols: u32) -> Vec<(u64, u64)> {
    let g = cols as u64 / 32;
    match format {
        Format::Int4G32T16 => vec![(0, g * 256), (g * 256, g * 32), (g * 288, g * 8)],
        Format::Mxfp8T16 => vec![(0, g * 512), (g * 512, g * 16)],
        Format::Q2Codes => vec![(0, cols as u64 / 64 * 64 * 4)],
        Format::Q2Params => vec![(0, cols as u64 / 64 * 16 * 2 * 2)],
        other => panic!("{other:?} is not a tiled format"),
    }
}

fn tile_bytes(format: Format, cols: u32) -> u64 {
    ceil_line(tile_planes(format, cols).iter().map(|&(_, len)| len).sum())
}

/// Planes of one expert record as `(rows, bytes per row)`: W1 codes, S1, W2 codes, S2
/// (WEIGHT_FORMAT.md §6.5, §6.6). W1 and S1 have one row per hidden unit; W2 and S2 one per
/// latent unit, with the hidden units along the row.
fn record_planes(format: Format, g: &Geometry) -> [(u64, u64); 4] {
    let (hidden, latent) = (g.moe_hidden as u64, g.moe_latent as u64);
    match format {
        // 2-bit codes; one FP16 scale per 64 columns.
        Format::W25Q2 => [(hidden, latent / 4), (hidden, latent / 64 * 2), (latent, hidden / 4), (latent, hidden / 64 * 2)],
        // 4-bit codes; one E8M0 scale per 32 columns.
        Format::Mxfp4 => [(hidden, latent / 2), (hidden, latent / 32), (latent, hidden / 2), (latent, hidden / 32)],
        other => panic!("{other:?} is not an expert format"),
    }
}

fn record_bytes(format: Format, g: &Geometry) -> u64 {
    record_planes(format, g).iter().map(|&(rows, row)| rows * row).sum()
}

fn bytes_of(format: Format, rows: u32, cols: u32, g: &Geometry) -> u64 {
    let (n, k) = (rows as u64, cols as u64);
    match format {
        Format::RawBf16 => n * k * 2,
        Format::RawF32 | Format::RawU32 => n * k * 4,
        Format::Int4G32T16 | Format::Mxfp8T16 | Format::Q2Codes | Format::Q2Params => {
            assert!(rows % TILE_ROWS == 0 && cols % 32 == 0, "[{rows}, {cols}] is not a whole number of tiles and groups");
            n / TILE_ROWS as u64 * tile_bytes(format, cols)
        }
        Format::W25Q2 | Format::Mxfp4 => n * record_bytes(format, g),
    }
}

impl Tensor {
    fn is_tiled(&self) -> bool {
        matches!(self.format, Format::Int4G32T16 | Format::Mxfp8T16 | Format::Q2Codes | Format::Q2Params)
    }

    /// Bytes of one row of a raw tensor, of one tile of a tiled one, of one record of an expert tensor.
    pub fn unit_bytes(&self, g: &Geometry) -> u64 {
        match self.format {
            Format::RawBf16 => self.cols as u64 * 2,
            Format::RawF32 | Format::RawU32 => self.cols as u64 * 4,
            Format::W25Q2 | Format::Mxfp4 => record_bytes(self.format, g),
            _ => tile_bytes(self.format, self.cols),
        }
    }

    /// The rows rank `rank` computes of a tensor split by rows, as merged ranges.
    pub fn rank_rows(&self, rank: usize) -> Vec<Range<u32>> {
        let Split::Rows(runs) = &self.split else { return Vec::new() };
        let mut out: Vec<Range<u32>> = Vec::new();
        for run in runs {
            let range = match (run.halved, rank) {
                (false, _) => run.first..run.first + run.rows,
                (true, 0) => run.first..run.first + run.rows / 2,
                (true, _) => run.first + run.rows / 2..run.first + run.rows,
            };
            match out.last_mut() {
                Some(last) if last.end == range.start => last.end = range.end,
                _ => out.push(range),
            }
        }
        out
    }

    /// The input columns rank `rank` sums over, for a tensor split by columns.
    pub fn rank_columns(&self, rank: usize) -> Range<u32> {
        match self.split {
            Split::Columns => rank as u32 * self.cols / 2..(rank as u32 + 1) * self.cols / 2,
            _ => 0..self.cols,
        }
    }

    /// What rank `rank` reads of one record of an expert tensor.
    pub fn record_view(&self, rank: usize, g: &Geometry) -> View {
        let record = record_bytes(self.format, g);
        match self.split {
            Split::Hidden => {
                let [w1, s1, w2, s2] = record_planes(self.format, g);
                let mut ranges = Vec::new();
                let mut offset = 0u64;
                // W1 and S1: the rank's half of the rows.
                for (rows, row) in [w1, s1] {
                    ranges.push((offset + rank as u64 * (rows / 2) * row, rows / 2 * row));
                    offset += rows * row;
                }
                // W2 and S2: the rank's half of every row.
                for (rows, row) in [w2, s2] {
                    ranges.extend((0..rows).map(|r| (offset + r * row + rank as u64 * (row / 2), row / 2)));
                    offset += rows * row;
                }
                View { exact: ranges.iter().map(|&(_, len)| len).sum(), lines: line_bytes(ranges) }
            }
            // A whole record or none of it; `view` and the ledger say how many.
            _ => View { exact: record, lines: ceil_line(record) },
        }
    }

    /// What rank `rank` reads of one instance when it reads everything its view selects.
    pub fn view(&self, rank: usize, g: &Geometry) -> View {
        assert!(rank < RANKS);
        let whole = View { exact: self.bytes, lines: ceil_line(self.bytes) };
        match &self.split {
            Split::Both => whole,
            // Any expert can be routed to either rank.
            Split::ExpertsBalanced => whole,
            Split::ExpertsById => View { exact: self.bytes / 2, lines: ceil_line(self.bytes / 2) },
            Split::Hidden => {
                let record = self.record_view(rank, g);
                View { exact: self.rows as u64 * record.exact, lines: self.rows as u64 * record.lines }
            }
            Split::Rows(_) => {
                let unit = self.unit_bytes(g);
                let per = if self.is_tiled() { TILE_ROWS as u64 } else { 1 };
                let ranges: Vec<(u64, u64)> =
                    self.rank_rows(rank).iter().map(|r| (r.start as u64 / per * unit, (r.end - r.start) as u64 / per * unit)).collect();
                View { exact: ranges.iter().map(|&(_, len)| len).sum(), lines: line_bytes(ranges) }
            }
            Split::Columns => {
                let groups = self.cols as u64 / 32;
                let ranges: Vec<(u64, u64)> = tile_planes(self.format, self.cols)
                    .iter()
                    .enumerate()
                    .map(|(plane, &(offset, len))| {
                        // Codes are cut anywhere on a 16-column border; the scales and zero points
                        // of a group that the cut goes through are needed on both sides.
                        let (parts, per) = if plane == 0 { (2 * groups, len / (2 * groups)) } else { (groups, len / groups) };
                        let (first, end) = if rank == 0 { (0, parts.div_ceil(2)) } else { (parts / 2, parts) };
                        (offset + first * per, (end - first) * per)
                    })
                    .collect();
                let tiles = (self.rows / TILE_ROWS) as u64;
                View { exact: tiles * ranges.iter().map(|&(_, len)| len).sum::<u64>(), lines: tiles * line_bytes(ranges) }
            }
        }
    }

    /// Bytes of one instance that both ranks use.
    pub fn both(&self, g: &Geometry) -> u64 {
        match &self.split {
            Split::Both => self.bytes,
            Split::Rows(runs) => {
                let per = if self.is_tiled() { TILE_ROWS as u64 } else { 1 };
                runs.iter().filter(|r| !r.halved).map(|r| r.rows as u64 / per * self.unit_bytes(g)).sum()
            }
            // An odd number of 32-column groups: the scales and zero points of the middle one.
            Split::Columns if (self.cols / 32) % 2 == 1 => {
                let per_group: u64 = tile_planes(self.format, self.cols)[1..].iter().map(|&(_, len)| len / (self.cols as u64 / 32)).sum();
                (self.rows / TILE_ROWS) as u64 * per_group
            }
            _ => 0,
        }
    }
}

/// The head a step runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// Every row of `head.lm`: `lossless_k0`.
    Full,
    /// The Q2 screen and a rescore of its candidates: `speculative`.
    Screen,
}

/// What a decode step is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepShape {
    pub name: &'static str,
    /// Slots that take part in the step.
    pub slots: u32,
    /// Draft steps K. A slot contributes `1 + K` rows to the trunk.
    pub drafts: u32,
    pub head: Head,
    /// Tokens of context per slot: what the indexer scans.
    pub context: u32,
}

impl StepShape {
    /// The step of SPEC.md §4.2 at the 5,633-token bench prompt.
    pub const C1_K2: StepShape = StepShape { name: "c1, K = 2", slots: 1, drafts: 2, head: Head::Screen, context: 5_633 };
    pub const C1_K0: StepShape = StepShape { name: "c1, K = 0", slots: 1, drafts: 0, head: Head::Full, context: 5_633 };
    pub const C8_K0: StepShape = StepShape { name: "c8, K = 0", slots: 8, drafts: 0, head: Head::Full, context: 5_633 };

    /// Rows of the trunk.
    pub fn rows(&self) -> u32 {
        self.slots * (1 + self.drafts)
    }

    /// Tokens a step yields on average, to the three decimals of SPEC.md §4.2: 2.143 at K = 2.
    pub fn tokens_per_step(&self) -> f64 {
        self.slots as f64 * ((1.0 + self.drafts as f64 * ACCEPTANCE) * 1e3).round() / 1e3
    }
}

/// Which bytes of a rank count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accounting {
    /// The bytes the kernels use: a lower bound on what is charged.
    Exact,
    /// Whole 128-byte lines: what the memory system charges.
    Lines,
    /// Whole lines of the slower rank, exchange interval by exchange interval: the step if a rank
    /// always waited for its slower peer in full. An upper bound: [`crate::overlap`] shows that
    /// two ranks in lock-step move at the mean of their work while they are less than one link
    /// time apart.
    Pace,
}

/// One line of the step ledger: a tensor role or a piece of state.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub name: &'static str,
    pub family: Family,
    pub stage: Stage,
    /// Bytes a step streams at TP = 1.
    pub tp1: f64,
    /// Of them, the bytes that do not halve: what each rank streams in full at TP = 2.
    pub both: f64,
    /// Bytes each rank streams at TP = 2.
    pub rank_exact: [f64; RANKS],
    pub rank_lines: [f64; RANKS],
    /// Whole-line bytes of the slower rank, summed over the instances.
    pub pace: f64,
}

/// What one step streams, at TP = 1 and on each rank at TP = 2.
#[derive(Debug, Clone, PartialEq)]
pub struct Ledger {
    pub shape: StepShape,
    pub entries: Vec<Entry>,
    pub launches: u32,
    pub exchanges: usize,
    /// FP32 bytes one rank sends in all exchanges of the step.
    pub payload_bytes: u64,
}

impl Ledger {
    pub fn tp1_bytes(&self) -> f64 {
        self.entries.iter().map(|e| e.tp1).sum()
    }

    pub fn both_bytes(&self) -> f64 {
        self.entries.iter().map(|e| e.both).sum()
    }

    pub fn rank_bytes(&self, rank: usize, accounting: Accounting) -> f64 {
        self.entries.iter().map(|e| e.rank(rank, accounting)).sum()
    }

    pub fn family_tp1(&self, family: Family) -> f64 {
        self.entries.iter().filter(|e| e.family == family).map(|e| e.tp1).sum()
    }

    pub fn stage_tp1(&self, stage: Stage) -> f64 {
        self.entries.iter().filter(|e| e.stage == stage).map(|e| e.tp1).sum()
    }

    pub fn stage_rank(&self, stage: Stage, rank: usize, accounting: Accounting) -> f64 {
        self.entries.iter().filter(|e| e.stage == stage).map(|e| e.rank(rank, accounting)).sum()
    }

    /// The step in the terms of [`projection`]: split and duplicated megabytes of the exact accounting.
    pub fn to_step(&self) -> projection::Step {
        let (tp1, both) = (self.tp1_bytes() / 1e6, self.both_bytes() / 1e6);
        projection::Step {
            name: self.shape.name,
            split_mb: tp1 - both,
            duplicated_mb: both,
            launches: self.launches as f64,
            exchanges: self.exchanges as f64,
            payload_bytes: self.payload_bytes as f64,
            tokens_per_step: self.shape.tokens_per_step(),
        }
    }

    /// Roofline step time at TP = 1 in ms.
    pub fn tp1_ms(&self, gb_per_s: f64) -> f64 {
        self.tp1_bytes() / 1e6 / gb_per_s + self.launches as f64 * projection::LAUNCH_MS
    }

    /// Roofline step time at TP = 2 in ms, every exchange paid in full.
    pub fn tp2_ms(&self, accounting: Accounting, gb_per_s: f64, link: &LinkModel) -> f64 {
        let bytes = (0..RANKS).map(|rank| self.rank_bytes(rank, accounting)).fold(0.0, f64::max);
        bytes / 1e6 / gb_per_s + self.launches as f64 * projection::LAUNCH_MS + self.to_step().exchange_ms(link)
    }
}

impl Entry {
    pub fn rank(&self, rank: usize, accounting: Accounting) -> f64 {
        match accounting {
            Accounting::Exact => self.rank_exact[rank],
            Accounting::Lines => self.rank_lines[rank],
            Accounting::Pace => self.pace,
        }
    }
}

/// What an exchange point does with the two partials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Collective {
    /// `p0 + p1` in rank order, the same bits on both ranks.
    AllReduce,
    /// Rank 0's values, then rank 1's.
    AllGather,
}

/// Where in the model an exchange point sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    GdpMixer,
    DsaMixer,
    /// The routed experts' sum, before the latent norm.
    MoeLatent,
    /// `latent_up` and the shared expert, which add up to the block's update ([`Exchanges`]).
    MoeUpdate,
    MlpUpdate,
    /// The head's candidates of both vocabulary halves.
    HeadCandidates,
    Eagle,
    DraftMixer,
    DraftLatent,
    DraftUpdate,
    DraftCandidates,
}

/// One exchange point of the step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExchangePoint {
    /// Position in the graph; it names the point's mailboxes and never changes between steps.
    pub point: usize,
    pub site: Site,
    /// Block of the trunk, or `None` for the head and the draft steps.
    pub block: Option<u32>,
    /// Draft step, or `None` for the trunk.
    pub draft: Option<u32>,
    pub collective: Collective,
    pub rows: u32,
    /// Values one rank sends per row.
    pub width: u32,
}

impl ExchangePoint {
    /// FP32 values one rank sends.
    pub fn values(&self) -> usize {
        self.rows as usize * self.width as usize
    }

    pub fn bytes(&self) -> u64 {
        4 * self.values() as u64
    }

    /// Whether independent work of the same block can run while the peer's half is on the wire
    /// (see [`crate::overlap`]): the mixer's sum of a latent MoE block is not needed before the
    /// routed experts are done, and the latent sum not before the shared expert is.
    pub fn hideable(&self, block_has_moe: bool) -> bool {
        match self.site {
            Site::GdpMixer | Site::DsaMixer => block_has_moe,
            Site::MoeLatent | Site::DraftMixer | Site::DraftLatent => true,
            _ => false,
        }
    }
}

/// Per-slot state and who holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatePartition {
    /// One mixer's recurrent state and convolution window; a rank holds its heads: half of each.
    pub gdp_recurrent_per_mixer: u64,
    pub gdp_conv_per_mixer: u64,
    /// All GDP mixers of one slot, both halves: one ring entry or one checkpoint at TP = 1.
    pub gdp_slot_bytes: u64,
    /// A rank's half of it: what the follower mirrors to the leader on the 64-token grid.
    pub gdp_rank_bytes: u64,
    /// The recurrent part of that half alone: the "12.6 MB per slot" ADR-009 first had.
    pub gdp_rank_recurrent_bytes: u64,
    /// KV row and indexer key of one token in all DSA mixers, the drafter's included. Both ranks hold them.
    pub kv_bytes_per_token: u64,
}

/// Trunk experts in the two Nano artifacts of WEIGHT_FORMAT.md §8.4. The MTP experts
/// are MXFP4 in both files. Changing the trunk records preserves the section alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoRecipe {
    W25,
    Mxfp4,
}

impl NanoRecipe {
    /// Each rank maps the entire file so it can continue alone.
    pub fn mapped_bytes(self) -> u64 {
        let g = Geometry::NEMOCHONK_NANO;
        let format = match self {
            Self::W25 => Format::W25Q2,
            Self::Mxfp4 => Format::Mxfp4,
        };
        let extra = record_bytes(format, &g) - record_bytes(Format::W25Q2, &g);
        ARTIFACT_FILE_BYTES + extra * u64::from(g.moe_experts) * u64::from(g.latent_moes())
    }
}

/// CPU budget for the AsRun decode graph. The tiny decoder and the wire each have
/// separate limits. Only [`Self::mailboxes`] returns a layout the protocol can address.
#[derive(Debug)]
pub struct NanoBudget {
    /// Maximum FP32 values per point before sealing.
    capacities: Vec<usize>,
    slots: usize,
    /// GDP ring entries per slot. The leader keeps both halves for fallback.
    pub ring_entries: u32,
}

impl NanoBudget {
    /// One active entry per slot. Cover all batch policies, including full K wherever
    /// the device has room (sparkplug-core: SPK_MAX_ENTRIES, SPK_STEP_ROWS, WindowLimits).
    /// Host drafts widen verification but do not add MTP exchanges.
    pub fn new(slots: u32, mtp_k: u32, host_k: u32) -> Result<Self, crate::TpError> {
        let k = mtp_k.max(host_k);
        if !(1..=16).contains(&slots) || k > 7 {
            return Err(crate::TpError::Unavailable(format!("Nano budget for {slots} entries and K = {k}")));
        }
        let plan = Plan::nemochonk_nano().as_run();
        let mut capacities = Vec::<usize>::new();
        for entries in 1..=slots {
            // At fixed entry count the widest window dominates every shorter one.
            // Exchange points are a common prefix. Later drafts can fit fewer entries.
            let drafts = k.min(32 / entries - 1);
            let shape = StepShape { slots: entries, drafts, ..StepShape::C1_K2 };
            for p in plan.exchange_points(&shape) {
                if p.draft.is_some_and(|d| d >= mtp_k) {
                    break;
                }
                if p.point == capacities.len() {
                    capacities.push(p.values());
                } else {
                    capacities[p.point] = capacities[p.point].max(p.values());
                }
            }
        }
        Ok(Self { capacities, slots: slots as usize, ring_entries: (k + 2).max(4) })
    }

    pub fn capacities(&self) -> &[usize] {
        &self.capacities
    }

    /// Channel capacities in FP32 words, including both banks, seals, and two mirror
    /// regions per slot. Refuse an unaddressable graph before allocating the window.
    pub fn mailboxes(&self) -> Result<Vec<usize>, crate::TpError> {
        use crate::{collective, mirror, seal};
        collective::check_points(self.capacities.len())?;
        let mut channels: Vec<_> = self.capacities.iter().flat_map(|&n| [n + seal::WORDS; collective::BANKS]).collect();
        let half = Plan::nemochonk_nano().state().gdp_rank_bytes as usize / 4;
        channels.extend(std::iter::repeat_n(half + seal::WORDS, self.slots * mirror::REGIONS));
        Ok(channels)
    }
}

/// Historical W25 deployment used to reproduce the ADR tables. See [`NanoBudget`] for current decode limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deployment {
    pub context: u32,
    pub slots: u32,
    /// Rows the exchange window is sized for in the trunk, and in a draft step.
    pub max_rows: u32,
    pub max_draft_rows: u32,
    pub ring_entries: u32,
    pub checkpoint_budget: u64,
}

impl Deployment {
    pub const DEFAULT: Deployment = Deployment { context: 131_072, slots: 8, max_rows: 16, max_draft_rows: 2, ring_entries: 4, checkpoint_budget: 4 << 30 };
}

/// One line of the memory plan, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FootprintItem {
    pub what: &'static str,
    pub tp1: u64,
    pub leader: u64,
    pub follower: u64,
}

/// Resident memory of an engine at TP = 1 and of each rank at TP = 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Footprint {
    pub items: Vec<FootprintItem>,
    /// Tensor bytes of the artifact that the graphs of each rank can touch.
    pub in_view: [View; RANKS],
    pub tensor_bytes: u64,
}

impl Footprint {
    pub fn tp1(&self) -> u64 {
        self.items.iter().map(|i| i.tp1).sum()
    }
    pub fn leader(&self) -> u64 {
        self.items.iter().map(|i| i.leader).sum()
    }
    pub fn follower(&self) -> u64 {
        self.items.iter().map(|i| i.follower).sum()
    }
}

/// The rank views of every tensor of the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub geometry: Geometry,
    pub moe: MoeSplit,
    pub exchanges: Exchanges,
    pub tensors: Vec<Tensor>,
}

/// Mean of `|X − n/2|` for `X` binomial `(n, ½)`: by how many experts a rank exceeds its half
/// when `n` experts fall on two ranks by a fair coin. Exact for whole `n` (De Moivre),
/// interpolated between.
pub fn binomial_mean_deviation(n: f64) -> f64 {
    // n · C(n − 1, ⌊(n − 1)/2⌋) / 2ⁿ, which is n/2 · C(2m, m) / 4ᵐ with m = ⌊n/2⌋: a product of
    // factors below 1, so nothing on the way leaves the range of an f64, however large n is.
    let whole = |n: f64| (1..=(n / 2.0) as u64).fold(n / 2.0, |value, j| value * (2 * j - 1) as f64 / (2 * j) as f64);
    let floor = n.floor();
    let (low, high) = (whole(floor), whole(floor + 1.0));
    low + (n - floor) * (high - low)
}

impl Plan {
    /// ADR-009's split of NemoChonk-Nano-95B-A7B.
    pub fn nemochonk_nano() -> Plan {
        Plan::new(Geometry::NEMOCHONK_NANO, MoeSplit::Hidden)
    }

    pub fn new(geometry: Geometry, moe: MoeSplit) -> Plan {
        let plan = Plan { geometry, moe, exchanges: Exchanges::AsWritten, tensors: inventory(&geometry, moe) };
        plan.check();
        plan
    }

    /// The same split with the exchanges of [`Exchanges::AsRun`].
    pub fn as_run(self) -> Plan {
        Plan { exchanges: Exchanges::AsRun, ..self }
    }

    /// Every run of a row split is whole tiles and whole units, and the cut of a halved run lies
    /// between two units and between two tiles: no head is cut and no tile is shared. (A unit
    /// need not be whole tiles: a value head of the tiny fixture has 24 rows, half of its run 48.)
    /// A column split cuts between two 16-column halves of a group, and a routed expert between
    /// two blocks of the 64-value rotation its hidden units go through.
    fn check(&self) {
        for t in &self.tensors {
            let runs = match &t.split {
                Split::Rows(runs) => runs,
                Split::Columns => {
                    assert!(t.cols % 32 == 0, "{}: {} columns are not whole groups", t.role, t.cols);
                    continue;
                }
                Split::Hidden => {
                    assert!(self.geometry.moe_hidden % 128 == 0, "{}: half of {} hidden units is not whole blocks of 64", t.role, self.geometry.moe_hidden);
                    continue;
                }
                _ => continue,
            };
            let tile = if t.is_tiled() { TILE_ROWS } else { 1 };
            let mut next = 0;
            for run in runs {
                assert_eq!(run.first, next, "{}: the runs do not tile the rows", t.role);
                assert!(
                    run.unit > 0 && run.first % tile == 0 && run.rows % tile == 0 && run.rows % run.unit == 0,
                    "{}: a run of {} rows from row {} is not whole tiles and whole units of {} rows",
                    t.role,
                    run.rows,
                    run.first,
                    run.unit
                );
                assert!(!run.halved || (run.rows / run.unit) % 2 == 0, "{}: {} units of {} rows cannot be cut in two", t.role, run.rows / run.unit, run.unit);
                assert!(!run.halved || run.rows / 2 % tile == 0, "{}: half of a run of {} rows is not whole tiles", t.role, run.rows);
                next = run.first + run.rows;
            }
            assert_eq!(next, t.rows, "{}: the runs do not cover the rows", t.role);
        }
    }

    pub fn tensor(&self, role: &str) -> &Tensor {
        self.tensors.iter().find(|t| t.role == role).unwrap_or_else(|| panic!("no tensor role {role:?}"))
    }

    pub fn tensor_count(&self) -> u32 {
        self.tensors.iter().map(|t| t.count).sum()
    }

    pub fn section_bytes(&self, section: Section) -> u64 {
        self.tensors.iter().filter(|t| t.section == section).map(|t| t.count as u64 * t.bytes).sum()
    }

    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.count as u64 * t.bytes).sum()
    }

    /// Tensor bytes of the artifact that rank `rank` reads in some step.
    pub fn in_view(&self, rank: usize) -> View {
        self.tensors.iter().fold(View::default(), |sum, t| {
            let v = t.view(rank, &self.geometry);
            View { exact: sum.exact + t.count as u64 * v.exact, lines: sum.lines + t.count as u64 * v.lines }
        })
    }

    /// Distinct routed experts of one latent MoE over `rows` rows (SPEC.md §4.2). The occupancy model is
    /// that of NemoChonk-Nano; no model has more of them than experts, or than its rows have routes.
    pub fn distinct_experts(&self, rows: u32) -> f64 {
        let g = &self.geometry;
        projection::distinct_experts(rows as f64).min(rows as f64 * g.moe_top_k as f64).min(g.moe_experts as f64)
    }

    /// Distinct routed experts of one draft step over `slots` rows. Every row has its routes, the ten of
    /// [`DRAFT_EXPERTS`] in NemoChonk-Nano, and each is taken to be another expert; no model has more of them
    /// than experts.
    pub fn draft_experts(&self, slots: u32) -> f64 {
        let g = &self.geometry;
        (DRAFT_EXPERTS.min(g.moe_top_k) as f64 * slots as f64).min(g.moe_experts as f64)
    }

    /// Expert records one latent MoE makes a rank stream when the step routes to `distinct`
    /// experts: bytes both ranks use, exact and whole-line bytes per rank, and the whole-line
    /// bytes of the slower rank.
    fn expert_load(&self, t: &Tensor, distinct: f64) -> (f64, [f64; RANKS], [f64; RANKS], f64) {
        let g = &self.geometry;
        let record = record_bytes(t.format, g) as f64;
        match t.split {
            Split::Hidden => {
                let views = [t.record_view(0, g), t.record_view(1, g)];
                let lines = views.map(|v| distinct * v.lines as f64);
                (0.0, views.map(|v| distinct * v.exact as f64), lines, lines[0].max(lines[1]))
            }
            Split::ExpertsById => {
                let half = distinct * record / 2.0;
                (0.0, [half; RANKS], [half; RANKS], half + binomial_mean_deviation(distinct) * record)
            }
            Split::ExpertsBalanced => {
                let half = distinct * record / 2.0;
                // The slower rank has ⌈n/2⌉ experts: half an expert more when n is odd. A count
                // that is only known as a mean is taken to be odd half of the time.
                let odd = if distinct.fract() != 0.0 {
                    0.5
                } else if distinct as u64 % 2 == 1 {
                    1.0
                } else {
                    0.0
                };
                (0.0, [half; RANKS], [half; RANKS], half + odd * 0.5 * record)
            }
            _ => unreachable!("{} is not an expert tensor", t.role),
        }
    }

    /// What one step of `shape` streams.
    pub fn ledger(&self, shape: &StepShape) -> Ledger {
        let g = &self.geometry;
        let (rows, slots, drafts) = (shape.rows() as f64, shape.slots as f64, shape.drafts as f64);
        let mut entries = Vec::new();
        for t in &self.tensors {
            // How often the step reads one instance, and which part of it.
            let times = match (t.read, shape.head) {
                (Read::Load | Read::Gather, _) => continue,
                (Read::Trunk, _) | (Read::HeadFull, Head::Full) | (Read::HeadScreen, Head::Screen) => 1.0,
                (Read::HeadScreen, Head::Full) => continue,
                (Read::Draft, _) => drafts,
                (Read::Experts | Read::DraftExperts | Read::HeadFull, _) => 0.0,
            };
            let count = t.count as f64;
            let entry = |name, tp1: f64, both: f64, exact: [f64; RANKS], lines: [f64; RANKS], pace: f64| Entry {
                name,
                family: t.family,
                stage: t.stage,
                tp1: count * tp1,
                both: count * both,
                rank_exact: exact.map(|b| count * b),
                rank_lines: lines.map(|b| count * b),
                pace: count * pace,
            };
            match t.read {
                Read::Experts | Read::DraftExperts => {
                    let (distinct, times) =
                        if t.read == Read::Experts { (self.distinct_experts(shape.rows()), 1.0) } else { (self.draft_experts(shape.slots), drafts) };
                    if times == 0.0 {
                        continue;
                    }
                    let (both, exact, lines, pace) = self.expert_load(t, distinct);
                    let record = record_bytes(t.format, g) as f64;
                    entries.push(entry(t.role, times * distinct * record, times * both, exact.map(|b| times * b), lines.map(|b| times * b), times * pace));
                }
                Read::HeadFull if shape.head == Head::Screen => {
                    // The rescore. A rank cannot know how the 40 best tiles of a row fall on the
                    // two halves of the vocabulary without an exchange, and an exchange costs
                    // more than the tiles: each rank rescores the 40 best tiles of its own half.
                    // Together they cover what TP = 1 rescores, and no rank reads less than TP = 1.
                    let tiles = rows * RESCORE_TILES as f64 * t.unit_bytes(g) as f64;
                    entries.push(Entry {
                        name: "head.lm (rescore)",
                        family: Family::State,
                        stage: t.stage,
                        tp1: tiles,
                        both: tiles,
                        rank_exact: [tiles; RANKS],
                        rank_lines: [tiles; RANKS],
                        pace: tiles,
                    });
                }
                _ => {
                    if times == 0.0 {
                        continue;
                    }
                    let views = [t.view(0, g), t.view(1, g)];
                    let lines = views.map(|v| times * v.lines as f64);
                    entries.push(entry(
                        t.role,
                        times * t.bytes as f64,
                        times * t.both(g) as f64,
                        views.map(|v| times * v.exact as f64),
                        lines,
                        lines[0].max(lines[1]),
                    ));
                }
            }
        }
        // State. The GDP state is read once and written once per row; a rank owns its heads.
        let (gdp, dsa) = (g.gdp_mixers() as f64, g.dsa_mixers() as f64);
        let state = |name, stage, tp1: f64, both: f64| {
            let rank = (tp1 - both) / 2.0 + both;
            Entry { name, family: Family::State, stage, tp1, both, rank_exact: [rank; RANKS], rank_lines: [rank; RANKS], pace: rank }
        };
        entries.push(state("GDP state", Stage::GdpMixer, gdp * g.gdp_recurrent_bytes() as f64 * (slots + rows), 0.0));
        // Both ranks gather the same 2,048 KV rows per row and scan the same indexer keys.
        let (gather, scan) = ((g.dsa_top_k as u64 * g.kv_row_bytes()) as f64, shape.context as f64 * g.indexer_key_bytes() as f64);
        entries.push(state("KV gather", Stage::DsaMixer, dsa * rows * gather, dsa * rows * gather));
        entries.push(state("indexer scan", Stage::DsaMixer, dsa * slots * scan, dsa * slots * scan));
        if shape.drafts > 0 {
            entries.push(state("KV gather (drafter)", Stage::DraftMixer, 2.0 * drafts * slots * gather, 2.0 * drafts * slots * gather));
            entries.push(state("indexer scan (drafter)", Stage::DraftMixer, drafts * slots * scan, drafts * slots * scan));
        }
        let points = self.exchange_points(shape);
        Ledger { shape: *shape, entries, launches: self.launches(shape), exchanges: points.len(), payload_bytes: points.iter().map(|p| p.bytes()).sum() }
    }

    /// Kernel launches of one step (CUDA_KERNELS.md §4.1).
    pub fn launches(&self, shape: &StepShape) -> u32 {
        let g = &self.geometry;
        let trunk: u32 = [Stage::GdpMixer, Stage::DsaMixer, Stage::Mlp].iter().map(|&s| stage_launches(s) * self.stage_instances(s, shape)).sum();
        let moe = g.latent_moes() * (stage_launches(Stage::MoeRouted) + stage_launches(Stage::MoeLatentUp) + stage_launches(Stage::MoeShared));
        // K01, the final K02, the head, K14 twice.
        let rest = 4 + stage_launches_head(shape.head);
        trunk + moe + rest + shape.drafts * DRAFT_STEP_LAUNCHES
    }

    /// How many times a step runs a stage.
    pub fn stage_instances(&self, stage: Stage, shape: &StepShape) -> u32 {
        let g = &self.geometry;
        match stage {
            Stage::Constants => 0,
            Stage::GdpMixer => g.gdp_mixers(),
            Stage::DsaMixer => g.dsa_mixers(),
            Stage::MoeRouted | Stage::MoeLatentUp | Stage::MoeShared => g.latent_moes(),
            Stage::Mlp => g.dense_mlps(),
            Stage::Head => 1,
            _ => shape.drafts,
        }
    }

    /// The exchange points of the step graph, in graph order.
    pub fn exchange_points(&self, shape: &StepShape) -> Vec<ExchangePoint> {
        let g = &self.geometry;
        let mut points: Vec<ExchangePoint> = Vec::new();
        let mut push = |site, block, draft, collective, rows, width| {
            let point = points.len();
            points.push(ExchangePoint { point, site, block, draft, collective, rows, width });
        };
        let rows = shape.rows();
        // The sums that the update of a latent MoE carries, and the rows of the first draft step.
        let (sums, fed) = match self.exchanges {
            Exchanges::AsWritten => (1, shape.slots),
            Exchanges::AsRun => (2, rows),
        };
        for b in g.blocks() {
            let site = if b.mixer == Mixer::Gdp { Site::GdpMixer } else { Site::DsaMixer };
            push(site, Some(b.index), None, Collective::AllReduce, rows, g.d_model);
            match b.ffn {
                Ffn::None => {}
                Ffn::DenseMlp => push(Site::MlpUpdate, Some(b.index), None, Collective::AllReduce, rows, g.d_model),
                Ffn::LatentMoe => {
                    push(Site::MoeLatent, Some(b.index), None, Collective::AllReduce, rows, g.moe_latent);
                    push(Site::MoeUpdate, Some(b.index), None, Collective::AllReduce, rows, sums * g.d_model);
                }
            }
        }
        // A candidate is a token id and a logit.
        push(Site::HeadCandidates, None, None, Collective::AllGather, rows, 2 * CANDIDATES);
        for d in 0..shape.drafts {
            let window = if d == 0 { fed } else { shape.slots };
            push(Site::Eagle, None, Some(d), Collective::AllReduce, window, g.d_model);
            push(Site::DraftMixer, None, Some(d), Collective::AllReduce, window, g.d_model);
            push(Site::DraftLatent, None, Some(d), Collective::AllReduce, shape.slots, g.moe_latent);
            push(Site::DraftUpdate, None, Some(d), Collective::AllReduce, shape.slots, sums * g.d_model);
            push(Site::DraftCandidates, None, Some(d), Collective::AllGather, shape.slots, 2 * CANDIDATES);
        }
        points
    }

    /// Whether `point` can hide behind work of its own rank: see [`ExchangePoint::hideable`].
    pub fn hideable(&self, point: &ExchangePoint) -> bool {
        let blocks = self.geometry.blocks();
        point.hideable(point.block.is_some_and(|b| blocks[b as usize].ffn == Ffn::LatentMoe))
    }

    /// Exchanges of a step that no reordering of a rank's own work can hide: the last one of
    /// every block, the mixer's in a block with a dense FFN, the head merge, and three of the
    /// five of a draft step.
    pub fn hard_exchanges(&self, shape: &StepShape) -> usize {
        self.exchange_points(shape).iter().filter(|p| !self.hideable(p)).count()
    }

    pub fn state(&self) -> StatePartition {
        let g = &self.geometry;
        let (recurrent, conv, mixers) = (g.gdp_recurrent_bytes(), g.gdp_conv_bytes(), g.gdp_mixers() as u64);
        StatePartition {
            gdp_recurrent_per_mixer: recurrent,
            gdp_conv_per_mixer: conv,
            gdp_slot_bytes: mixers * (recurrent + conv),
            gdp_rank_bytes: mixers * (recurrent + conv) / 2,
            gdp_rank_recurrent_bytes: mixers * recurrent / 2,
            kv_bytes_per_token: (g.dsa_mixers() as u64 + 1) * (g.kv_row_bytes() + g.indexer_key_bytes()),
        }
    }

    /// Historical two-draft estimate, before seals and registered layout. Each point has two banks, each a send area, a
    /// receive area and their two flags; one abort word and one fault word; whole pages.
    pub fn exchange_window_bytes(&self, d: &Deployment) -> u64 {
        // The graph with the most points: every draft step present.
        let widest = StepShape { name: "window", slots: 1, drafts: 2, head: Head::Screen, context: 0 };
        let points = self.exchange_points(&widest);
        // An exchange with a row for each token of the window, or with one per slot.
        let areas: u64 = points.iter().map(|p| 4 * p.width as u64 * if p.rows == widest.rows() { d.max_rows } else { d.max_draft_rows } as u64).sum();
        (crate::collective::BANKS as u64 * (2 * areas + 16 * points.len() as u64) + 16).div_ceil(4096) * 4096
    }

    /// The historical W25 memory plan of ARCHITECTURE.md §6, per rank. Scratch and staging are the same on
    /// every rank and at TP = 1 and are left out.
    pub fn footprint(&self, d: &Deployment) -> Footprint {
        let s = self.state();
        let (slots, ring) = (d.slots as u64, d.ring_entries as u64);
        // Whole ones; without a GDP mixer there is nothing to checkpoint.
        let checkpoints = d.checkpoint_budget.checked_div(s.gdp_slot_bytes).unwrap_or(0) * s.gdp_slot_bytes;
        let window = self.exchange_window_bytes(d);
        let items = vec![
            // Both ranks map the whole file: the leader must be able to continue alone.
            FootprintItem { what: "artifact (.splug, mapped)", tp1: ARTIFACT_FILE_BYTES, leader: ARTIFACT_FILE_BYTES, follower: ARTIFACT_FILE_BYTES },
            // Both ranks compute the k and v rows and the indexer keys of every token.
            FootprintItem {
                what: "KV arenas",
                tp1: slots * d.context as u64 * s.kv_bytes_per_token,
                leader: slots * d.context as u64 * s.kv_bytes_per_token,
                follower: slots * d.context as u64 * s.kv_bytes_per_token,
            },
            // The leader keeps whole ring entries: after a fallback it holds both halves.
            FootprintItem {
                what: "GDP state rings",
                tp1: slots * ring * s.gdp_slot_bytes,
                leader: slots * ring * s.gdp_slot_bytes,
                follower: slots * ring * s.gdp_rank_bytes,
            },
            // The prefix cache lives on the leader; a checkpoint is its half and the mirrored half.
            FootprintItem { what: "GDP checkpoints", tp1: checkpoints, leader: checkpoints, follower: 0 },
            // Two alternating regions per slot for the follower's half on the 64-token grid.
            FootprintItem { what: "GDP mirror regions", tp1: 0, leader: slots * 2 * s.gdp_rank_bytes, follower: 0 },
            FootprintItem { what: "exchange window", tp1: 0, leader: window, follower: window },
        ];
        Footprint { items, in_view: [self.in_view(0), self.in_view(1)], tensor_bytes: self.tensor_bytes() }
    }

    /// A 64-bit digest of the plan (FNV-1a over its canonical description). Both ranks derive
    /// the plan on their own; the handshake of ADR-009 can compare this next to
    /// `payload_blake3` so that two builds that would cut a tensor differently never exchange.
    pub fn digest(&self) -> u64 {
        let mut hash = Fnv::default();
        let g = &self.geometry;
        hash.bytes(g.pattern.as_bytes());
        for value in [
            g.d_model,
            g.vocab,
            g.gdp_heads,
            g.gdp_key_dim,
            g.gdp_value_dim,
            g.gdp_householder,
            g.gdp_conv_kernel,
            g.dsa_query_heads,
            g.dsa_head_dim,
            g.dsa_kv_dim,
            g.dsa_indexer_heads,
            g.dsa_indexer_dim,
            g.dsa_top_k,
            g.moe_experts,
            g.moe_top_k,
            g.moe_latent,
            g.moe_hidden,
            g.mlp_hidden,
            g.shortlist_rows,
            self.moe as u32,
        ] {
            hash.word(value as u64);
        }
        for t in &self.tensors {
            hash.bytes(t.role.as_bytes());
            for value in [t.format as u64, t.count as u64, t.rows as u64, t.cols as u64, t.bytes] {
                hash.word(value);
            }
            match &t.split {
                Split::Both => hash.word(0),
                Split::Rows(runs) => {
                    hash.word(1);
                    for run in runs {
                        for value in [run.first, run.rows, run.unit, run.halved as u32] {
                            hash.word(value as u64);
                        }
                    }
                }
                Split::Columns => hash.word(2),
                Split::Hidden => hash.word(3),
                Split::ExpertsById => hash.word(4),
                Split::ExpertsBalanced => hash.word(5),
            }
        }
        if self.exchanges == Exchanges::AsRun {
            hash.word(6);
        }
        hash.0
    }
}

struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        // A terminator, so that two strings in a row are not their concatenation.
        self.0 = (self.0 ^ 0xff).wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn word(&mut self, value: u64) {
        for b in value.to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// Launches of a draft step (CUDA_KERNELS.md §4.1).
pub const DRAFT_STEP_LAUNCHES: u32 = 22;

/// Launches of one instance of a stage, the K02 read in front of it included
/// (CUDA_KERNELS.md §4.1). The draft stages add up to [`DRAFT_STEP_LAUNCHES`].
pub const fn stage_launches(stage: Stage) -> u32 {
    match stage {
        Stage::Constants => 0,
        // K02, K03 (`wqkv_gate`), K09, K03 (`o_proj`).
        Stage::GdpMixer => 4,
        // K02, K03 (`qkv`), K11 append, K03 (`wq_b`), K11 top-k, K12, K03 (`o_proj`).
        Stage::DsaMixer => 7,
        // K02, K05 twice, K03 (`latent_down`), K06 W1 and W2.
        Stage::MoeRouted => 6,
        // K06 reduce and norm, K03 (`latent_up`).
        Stage::MoeLatentUp => 2,
        Stage::MoeShared => 2,
        // K02, K03 twice.
        Stage::Mlp => 3,
        // The head alone; K01, the final K02 and K14 twice are counted with the step.
        Stage::Head => 1,
        // K01, K02 (`norm_e`, `norm_h`), K03 (`eagle`).
        Stage::DraftEagle => 3,
        // K02, K03 (`qkv`), K11 twice, K03 (`wq_b`), K12, K03 (`o_proj`).
        Stage::DraftMixer => 7,
        // K02 (post-attention and shortcut), K05 twice, K03 (`latent_down`), K08 twice.
        Stage::DraftRouted => 6,
        Stage::DraftLatentUp => 2,
        Stage::DraftShared => 2,
        // The final K02 and the draft head.
        Stage::DraftHead => 2,
    }
}

/// Launches of the head: one for the full head, a screen and a rescore otherwise.
pub const fn stage_launches_head(head: Head) -> u32 {
    match head {
        Head::Full => 1,
        Head::Screen => 2,
    }
}

/// The tensor table of WEIGHT_FORMAT.md §8.4 (recipe `w25-int4-mxfp8`) with the rank view of every row.
fn inventory(g: &Geometry, moe: MoeSplit) -> Vec<Tensor> {
    use Format::*;
    let d = g.d_model;
    let (gdp, dsa, moes, mlps, blocks) = (g.gdp_mixers(), g.dsa_mixers(), g.latent_moes(), g.dense_mlps(), g.blocks().len() as u32);
    let ffns = moes + mlps;
    let experts = match moe {
        MoeSplit::Hidden => Split::Hidden,
        MoeSplit::ExpertsById => Split::ExpertsById,
        MoeSplit::ExpertsBalanced => Split::ExpertsBalanced,
    };
    // Runs of rows cut in half, one after another, from `(rows, rows that stay together)`.
    let halved = |parts: &[(u32, u32)]| {
        let mut first = 0;
        let runs = parts
            .iter()
            .map(|&(rows, unit)| {
                let run = RowRun { first, rows, unit, halved: true };
                first += rows;
                run
            })
            .collect();
        Split::Rows(runs)
    };
    let [q, k, v, gate] = g.gdp_parts();
    // Rows of one GDP head in the q, k, v and gate parts.
    let (hq, hk, hv, hg) = (q / g.gdp_heads, k / g.gdp_heads, v / g.gdp_heads, gate / g.gdp_heads);
    let dsa_q = g.dsa_query_heads * g.dsa_head_dim;
    let dsa_kv = 2 * g.dsa_kv_dim;
    // The q rows by query head; the k and v rows on both ranks, which keep the whole KV arena.
    let qkv = Split::Rows(vec![
        RowRun { first: 0, rows: dsa_q, unit: g.dsa_head_dim, halved: true },
        RowRun { first: dsa_q, rows: dsa_kv, unit: TILE_ROWS, halved: false },
    ]);
    let indexer_keys = g.dsa_indexer_dim + g.dsa_indexer_heads;

    let mut out: Vec<Tensor> = Vec::new();
    let mut add = |section, role, format, count, rows, cols, read, family, stage, split| {
        out.push(Tensor { section, role, format, count, rows, cols, bytes: bytes_of(format, rows, cols, g), read, family, stage, split });
    };
    let small = (Read::Load, Family::Constants, Stage::Constants, Split::Both);
    use Section::*;

    add(Trunk, "mixer norm weight", RawBf16, blocks, 1, d, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "mixer residual logits", RawBf16, blocks, 3, 3, small.0, small.1, small.2, small.3.clone());
    add(
        Trunk,
        "gdp.wqkv_gate",
        Int4G32T16,
        gdp,
        q + k + v + gate,
        d,
        Read::Trunk,
        Family::K03Linear,
        Stage::GdpMixer,
        halved(&[(q, hq), (k, hk), (v, hv), (gate, hg)]),
    );
    add(
        Trunk,
        "gdp.w_decay_beta",
        RawBf16,
        gdp,
        g.gdp_heads * (1 + g.gdp_householder),
        d,
        Read::Trunk,
        Family::K09Gdp,
        Stage::GdpMixer,
        halved(&[(g.gdp_heads, 1), (g.gdp_heads * g.gdp_householder, g.gdp_householder)]),
    );
    add(Trunk, "gdp.conv1d", RawBf16, gdp, q + k + v, g.gdp_conv_kernel, Read::Trunk, Family::K09Gdp, Stage::GdpMixer, halved(&[(q, hq), (k, hk), (v, hv)]));
    add(Trunk, "gdp.decay params", RawBf16, gdp, 2, g.gdp_heads, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "gdp.o_norm weight", RawBf16, gdp, 1, gate, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "gdp.o_proj", Int4G32T16, gdp, d, gate, Read::Trunk, Family::K03Linear, Stage::GdpMixer, Split::Columns);
    add(Trunk, "dsa.qkv_proj", Mxfp8T16, dsa, dsa_q + dsa_kv, d, Read::Trunk, Family::K03Linear, Stage::DsaMixer, qkv.clone());
    add(Trunk, "dsa.o_proj", Mxfp8T16, dsa, d, dsa_q, Read::Trunk, Family::K03Linear, Stage::DsaMixer, Split::Columns);
    add(Trunk, "dsa.indexer.wq_b", Mxfp8T16, dsa, g.dsa_indexer_heads * g.dsa_indexer_dim, d, Read::Trunk, Family::K03Linear, Stage::DsaMixer, Split::Both);
    add(Trunk, "dsa.indexer.wk_weights_proj", RawBf16, dsa, indexer_keys, d, Read::Trunk, Family::K11Indexer, Stage::DsaMixer, Split::Both);
    add(Trunk, "dsa.indexer.q_input_norm", RawBf16, dsa, 2, d, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "dsa.indexer.k_norm", RawBf16, dsa, 2, g.dsa_indexer_dim, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "FFN norm weight", RawBf16, ffns, 1, d, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "FFN residual logits", RawBf16, ffns, 3, 3, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "mlp.w1", Int4G32T16, mlps, g.mlp_hidden, d, Read::Trunk, Family::K03Linear, Stage::Mlp, halved(&[(g.mlp_hidden, TILE_ROWS)]));
    add(Trunk, "mlp.w2", Int4G32T16, mlps, d, g.mlp_hidden, Read::Trunk, Family::K03Linear, Stage::Mlp, Split::Columns);
    add(Trunk, "moe.shortcut", RawBf16, moes, 1, d + 3, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "moe.gate", RawBf16, moes, g.moe_experts, d, Read::Trunk, Family::K05Router, Stage::MoeRouted, Split::Both);
    add(Trunk, "moe.router_biases", RawF32, moes, 1, g.moe_experts, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "moe.latent_down", Mxfp8T16, moes, g.moe_latent, d, Read::Trunk, Family::K03Linear, Stage::MoeRouted, Split::Both);
    add(Trunk, "moe.latent_norm weight", RawBf16, moes, 1, g.moe_latent, small.0, small.1, small.2, small.3.clone());
    add(Trunk, "moe.latent_up", Mxfp8T16, moes, d, g.moe_latent, Read::Trunk, Family::K03Linear, Stage::MoeLatentUp, Split::Columns);
    add(Trunk, "moe.shared.w1", Int4G32T16, moes, g.moe_hidden, d, Read::Trunk, Family::K03Linear, Stage::MoeShared, halved(&[(g.moe_hidden, TILE_ROWS)]));
    add(Trunk, "moe.shared.w2", Int4G32T16, moes, d, g.moe_hidden, Read::Trunk, Family::K03Linear, Stage::MoeShared, Split::Columns);
    add(Trunk, "final norm and readout logits", RawBf16, 1, 1, d + 3, small.0, small.1, small.2, small.3.clone());

    add(Experts, "moe.experts", W25Q2, moes, g.moe_experts, 0, Read::Experts, Family::K06Experts, Stage::MoeRouted, experts.clone());

    // The vocabulary by tiles: the lower token ids on rank 0, so that a tie goes to the lower id.
    add(Head, "head.lm", Int4G32T16, 1, g.vocab, d, Read::HeadFull, Family::K13Head, Stage::Head, halved(&[(g.vocab, TILE_ROWS)]));
    add(Head, "head.q2.codes", Q2Codes, 1, g.vocab, d, Read::HeadScreen, Family::K13Head, Stage::Head, halved(&[(g.vocab, TILE_ROWS)]));
    add(Head, "head.q2.params", Q2Params, 1, g.vocab, d, Read::HeadScreen, Family::K13Head, Stage::Head, halved(&[(g.vocab, TILE_ROWS)]));

    add(Embed, "embed.tok", RawBf16, 1, g.vocab, d, Read::Gather, Family::Constants, Stage::Constants, Split::Both);

    add(Mtp, "mtp.norms", RawBf16, 1, 6, d, small.0, small.1, small.2, small.3.clone());
    // The fusion's input is the embedding beside the trunk's hidden state: one half each.
    add(Mtp, "mtp.eagle", Int4G32T16, 1, d, 2 * d, Read::Draft, Family::Drafter, Stage::DraftEagle, Split::Columns);
    add(Mtp, "mtp.dsa.qkv_proj", Mxfp8T16, 1, dsa_q + dsa_kv, d, Read::Draft, Family::Drafter, Stage::DraftMixer, qkv);
    add(Mtp, "mtp.dsa.o_proj", Mxfp8T16, 1, d, dsa_q, Read::Draft, Family::Drafter, Stage::DraftMixer, Split::Columns);
    add(Mtp, "mtp.dsa.indexer.wq_b", Mxfp8T16, 1, g.dsa_indexer_heads * g.dsa_indexer_dim, d, Read::Draft, Family::Drafter, Stage::DraftMixer, Split::Both);
    add(Mtp, "mtp.dsa.indexer.wk_weights_proj", RawBf16, 1, indexer_keys, d, Read::Draft, Family::Drafter, Stage::DraftMixer, Split::Both);
    add(Mtp, "mtp.dsa.indexer norms", RawBf16, 1, 2, d + g.dsa_indexer_dim, small.0, small.1, small.2, small.3.clone());
    add(Mtp, "mtp.moe.gate", RawBf16, 1, g.moe_experts, d, Read::Draft, Family::Drafter, Stage::DraftRouted, Split::Both);
    add(Mtp, "mtp.moe.router_biases", RawF32, 1, 1, g.moe_experts, small.0, small.1, small.2, small.3.clone());
    add(Mtp, "mtp.moe.latent_down", Mxfp8T16, 1, g.moe_latent, d, Read::Draft, Family::Drafter, Stage::DraftRouted, Split::Both);
    add(Mtp, "mtp.moe.latent_norm weight", RawBf16, 1, 1, g.moe_latent, small.0, small.1, small.2, small.3.clone());
    add(Mtp, "mtp.moe.latent_up", Mxfp8T16, 1, d, g.moe_latent, Read::Draft, Family::Drafter, Stage::DraftLatentUp, Split::Columns);
    add(Mtp, "mtp.moe.shared.w1", Int4G32T16, 1, g.moe_hidden, d, Read::Draft, Family::Drafter, Stage::DraftShared, halved(&[(g.moe_hidden, TILE_ROWS)]));
    add(Mtp, "mtp.moe.shared.w2", Int4G32T16, 1, d, g.moe_hidden, Read::Draft, Family::Drafter, Stage::DraftShared, Split::Columns);
    // The shortlist ids ascend, so the first half of the draft head is the lower token ids.
    add(Mtp, "mtp.draft_head", Int4G32T16, 1, g.shortlist_rows, d, Read::Draft, Family::Drafter, Stage::DraftHead, halved(&[(g.shortlist_rows, TILE_ROWS)]));
    add(Mtp, "mtp.shortlist_ids", RawU32, 1, 1, g.shortlist_rows, small.0, small.1, small.2, small.3);
    add(Mtp, "mtp.moe.experts", Mxfp4, 1, g.moe_experts, 0, Read::DraftExperts, Family::Drafter, Stage::DraftRouted, experts);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{LINK, PRACTICAL_GB_S};

    const MB: f64 = 1e6;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    fn indices(blocks: &[Block], which: impl Fn(&Block) -> bool) -> Vec<u32> {
        blocks.iter().filter(|b| which(b)).map(|b| b.index).collect()
    }

    /// WEIGHT_FORMAT.md §4.2: 72 sublayers, 40 blocks.
    #[test]
    fn the_pattern_gives_the_blocks_of_the_model() {
        let g = Geometry::NEMOCHONK_NANO;
        let blocks = g.blocks();
        assert_eq!((g.pattern.len(), blocks.len()), (72, 40));
        assert_eq!((g.gdp_mixers(), g.dsa_mixers(), g.latent_moes(), g.dense_mlps()), (32, 8, 28, 4));
        assert_eq!(indices(&blocks, |b| b.mixer == Mixer::Dsa), [3, 7, 12, 17, 22, 27, 32, 36]);
        assert_eq!(indices(&blocks, |b| b.ffn == Ffn::DenseMlp), [0, 1, 38, 39]);
        assert_eq!(indices(&blocks, |b| b.ffn == Ffn::None), [2, 6, 11, 16, 21, 26, 31, 35]);
        assert_eq!(indices(&blocks, |b| b.ffn == Ffn::LatentMoe).len(), 28);
        assert_eq!(g.gdp_parts(), [3_072, 9_216, 4_608, 1_536]);
        assert_eq!((g.gdp_recurrent_bytes(), g.gdp_conv_bytes(), g.kv_row_bytes(), g.indexer_key_bytes()), (786_432, 101_376, 528, 132));
    }

    /// WEIGHT_FORMAT.md §8.4, row by row and in total.
    #[test]
    fn the_inventory_is_the_byte_budget_of_the_artifact() {
        let plan = Plan::nemochonk_nano();
        for (role, count, bytes) in [
            ("gdp.wqkv_gate", 32, 32_735_232u64),
            ("gdp.w_decay_beta", 32, 589_824),
            ("gdp.conv1d", 32, 135_168),
            ("gdp.o_proj", 32, 2_727_936),
            ("dsa.qkv_proj", 8, 14_598_144),
            ("dsa.o_proj", 8, 12_976_128),
            ("dsa.indexer.wq_b", 8, 1_622_016),
            ("dsa.indexer.wk_weights_proj", 8, 811_008),
            ("mlp.w1", 4, 21_823_488),
            ("mlp.w2", 4, 21_823_488),
            ("moe.shortcut", 28, 6_150),
            ("moe.gate", 28, 3_145_728),
            ("moe.latent_down", 28, 2_433_024),
            ("moe.latent_up", 28, 2_433_024),
            ("moe.shared.w1", 28, 7_274_496),
            ("moe.shared.w2", 28, 7_274_496),
            ("moe.experts", 28, 905_969_664),
            ("head.lm", 1, 465_567_744),
            ("head.q2.codes", 1, 201_326_592),
            ("head.q2.params", 1, 50_331_648),
            ("embed.tok", 1, 1_610_612_736),
            ("mtp.eagle", 1, 10_911_744),
            ("mtp.dsa.indexer norms", 1, 12_800),
            ("mtp.draft_head", 1, 79_564_800),
            ("mtp.shortlist_ids", 1, 179_200),
            ("mtp.moe.experts", 1, 1_711_276_032),
        ] {
            let t = plan.tensor(role);
            assert_eq!((t.count, t.bytes), (count, bytes), "{role}");
        }
        assert_eq!(plan.tensors.iter().filter(|t| t.section == Section::Trunk).map(|t| t.count).sum::<u32>(), 617);
        assert_eq!(plan.tensor_count(), 666);
        assert_eq!(plan.section_bytes(Section::Trunk), 2_205_295_038);
        assert_eq!(plan.section_bytes(Section::Experts), 25_367_150_592);
        assert_eq!(plan.section_bytes(Section::Head), 717_225_984);
        assert_eq!(plan.section_bytes(Section::Embed), 1_610_612_736);
        assert_eq!(plan.section_bytes(Section::Mtp), 1_854_553_088);
        assert_eq!(plan.tensor_bytes(), 31_754_837_438);
        assert_eq!(plan.tensor_bytes() + ARTIFACT_METADATA_BYTES + ARTIFACT_PADDING_BYTES, ARTIFACT_FILE_BYTES);
        // The read class "dense": what every decode step streams of the trunk.
        let dense: u64 = plan.tensors.iter().filter(|t| t.read == Read::Trunk).map(|t| t.count as u64 * t.bytes).sum();
        assert_eq!(dense, 2_204_368_896);
    }

    /// The two rank views of a tensor cover it: every byte is read by at least one rank, and
    /// by both only where the plan says so.
    #[test]
    fn the_two_views_of_every_tensor_cover_it() {
        let geometries = [Geometry::NEMOCHONK_NANO, Geometry::TINY_FIXTURE];
        for (geometry, moe) in geometries.iter().flat_map(|&g| [MoeSplit::Hidden, MoeSplit::ExpertsById, MoeSplit::ExpertsBalanced].map(|moe| (g, moe))) {
            let plan = Plan::new(geometry, moe);
            let g = &plan.geometry;
            for t in &plan.tensors {
                let (v0, v1) = (t.view(0, g), t.view(1, g));
                let both = t.both(g);
                assert_eq!(v0.exact, v1.exact, "{}: the ranks read the same amount", t.role);
                assert!(v0.lines >= v0.exact && v1.lines >= v1.exact, "{}", t.role);
                // A tile is padded to whole lines, and nobody reads the padding of a column split.
                // The widths of NemoChonk-Nano need none.
                let padding = match t.split {
                    Split::Columns => (t.rows / TILE_ROWS) as u64 * (t.unit_bytes(g) - tile_planes(t.format, t.cols).iter().map(|&(_, len)| len).sum::<u64>()),
                    _ => 0,
                };
                assert!(padding == 0 || geometry == Geometry::TINY_FIXTURE, "{}", t.role);
                match &t.split {
                    Split::ExpertsBalanced => assert_eq!(v0.exact, t.bytes, "{}", t.role),
                    _ => assert_eq!(v0.exact + v1.exact - both + padding, t.bytes, "{}", t.role),
                }
                if let Split::Rows(_) = &t.split {
                    // Every row belongs to rank 0, to rank 1 or to both, and the ranges say which.
                    let mut owners = vec![0u8; t.rows as usize];
                    for rank in 0..RANKS {
                        for range in t.rank_rows(rank) {
                            owners[range.start as usize..range.end as usize].iter_mut().for_each(|o| *o |= 1 << rank);
                        }
                    }
                    assert!(owners.iter().all(|&o| o != 0), "{}: a row nobody computes", t.role);
                    let shared = owners.iter().filter(|&&o| o == 3).count() as u64;
                    let per = if t.is_tiled() { TILE_ROWS as u64 } else { 1 };
                    assert_eq!(shared / per * t.unit_bytes(g), both, "{}", t.role);
                }
            }
        }
    }

    #[test]
    fn rows_are_cut_by_head_and_the_vocabulary_by_tiles() {
        let plan = Plan::nemochonk_nano();
        let g = &plan.geometry;
        // Twelve of 24 GDP heads: half of the q, k, v and gate rows, each part head-major.
        let wqkv = plan.tensor("gdp.wqkv_gate");
        assert_eq!(wqkv.rank_rows(0), [0..1_536, 3_072..7_680, 12_288..14_592, 16_896..17_664]);
        assert_eq!(wqkv.rank_rows(1), [1_536..3_072, 7_680..12_288, 14_592..16_896, 17_664..18_432]);
        assert_eq!(wqkv.view(0, g), View { exact: 16_367_616, lines: 16_367_616 });
        assert_eq!(plan.tensor("gdp.w_decay_beta").rank_rows(1), [12..24, 60..96]);
        assert_eq!(plan.tensor("gdp.conv1d").view(1, g), View { exact: 67_584, lines: 67_584 });
        // Eight of 16 query heads; the k and v rows on both ranks.
        let qkv = plan.tensor("dsa.qkv_proj");
        assert_eq!(qkv.rank_rows(0), [0..2_048, 4_096..4_608]);
        assert_eq!(qkv.rank_rows(1), vec![2_048..4_608]);
        assert_eq!((qkv.view(0, g).exact, qkv.view(1, g).lines, qkv.both(g)), (8_110_080, 8_110_080, 1_622_016));
        // The lower token ids on rank 0, in the full head, the screen and the draft head alike.
        assert_eq!(plan.tensor("head.lm").rank_rows(0), vec![0..131_072]);
        assert_eq!(plan.tensor("head.q2.codes").view(1, g), View { exact: 100_663_296, lines: 100_663_296 });
        assert_eq!(plan.tensor("mtp.draft_head").rank_rows(1), vec![22_400..44_800]);
        // Columns: the heads of `o_proj`, the hidden units of `w2`, the two inputs of the fusion.
        assert_eq!(plan.tensor("gdp.o_proj").rank_columns(1), 768..1_536);
        assert_eq!(plan.tensor("mtp.eagle").rank_columns(0), 0..3_072);
        assert_eq!(plan.tensor("mlp.w1").rank_columns(1), 0..3_072, "a row split reads every column");
    }

    /// Where half of a tile, or of an expert, is not a whole number of 128-byte lines.
    #[test]
    fn a_column_half_is_charged_in_whole_lines() {
        let plan = Plan::nemochonk_nano();
        let g = &plan.geometry;
        assert_eq!(line_bytes([(0, 1), (100, 28), (128, 1), (300, 100)]), 4 * 128);
        // Line-aligned halves: groups in multiples of 32 (INT4) or 16 (MXFP8).
        for role in ["mlp.w2", "moe.shared.w2", "dsa.o_proj", "mtp.eagle"] {
            let t = plan.tensor(role);
            for rank in 0..RANKS {
                assert_eq!(t.view(rank, g), View { exact: t.bytes / 2, lines: t.bytes / 2 }, "{role}");
            }
        }
        // `gdp.o_proj`: 48 groups; the zero points of a tile are three lines, and half is one and a half.
        let o_proj = plan.tensor("gdp.o_proj");
        for rank in 0..RANKS {
            assert_eq!(o_proj.view(rank, g), View { exact: 1_363_968, lines: 1_363_968 + 192 * 64 }, "rank {rank}");
        }
        // `moe.latent_up`: 24 groups; the scales of a tile are three lines.
        assert_eq!(plan.tensor("moe.latent_up").view(1, g), View { exact: 1_216_512, lines: 1_216_512 + 192 * 64 });
        // A routed expert: W1 and S1 by rows and W2 by half rows are whole lines; S2 is one
        // line per row, and both ranks need half of every one of them.
        let experts = plan.tensor("moe.experts");
        assert_eq!(experts.unit_bytes(g), 1_769_472);
        for rank in 0..RANKS {
            assert_eq!(experts.record_view(rank, g), View { exact: 884_736, lines: 884_736 + 49_152 }, "rank {rank}");
        }
        let draft = plan.tensor("mtp.moe.experts");
        assert_eq!((draft.unit_bytes(g), draft.record_view(0, g)), (3_342_336, View { exact: 1_671_168, lines: 1_671_168 + 49_152 }));
        // Whole experts have no such line.
        let by_id = Plan::new(Geometry::NEMOCHONK_NANO, MoeSplit::ExpertsById);
        assert_eq!(by_id.tensor("moe.experts").view(0, g), View { exact: 452_984_832, lines: 452_984_832 });
    }

    /// CUDA_KERNELS.md §4.2 and ADR-009 "Context", from the tensor table.
    #[test]
    fn the_ledger_of_a_k2_step_is_that_of_the_kernel_document_and_of_adr_009() {
        let plan = Plan::nemochonk_nano();
        let ledger = plan.ledger(&StepShape::C1_K2);
        let family = |f| ledger.family_tp1(f) / MB;
        close(family(Family::K03Linear), 2_086.6, 0.05, "K03 linear_decode (trunk)");
        assert_eq!(ledger.family_tp1(Family::K03Linear), 2_086_600_704.0);
        assert_eq!(ledger.family_tp1(Family::K05Router), 88_080_384.0);
        close(family(Family::K06Experts), 1_098.9, 0.05, "K06 w25_decode");
        assert_eq!(ledger.family_tp1(Family::K09Gdp), 23_199_744.0);
        assert_eq!(ledger.family_tp1(Family::K11Indexer), 6_488_064.0);
        assert_eq!(ledger.family_tp1(Family::K13Head), 251_658_240.0);
        assert_eq!(ledger.family_tp1(Family::Drafter), 2.0 * 176_467_968.0);
        let state = |name: &str| ledger.entries.iter().filter(|e| e.name.starts_with(name)).map(|e| e.tp1).sum::<f64>();
        assert_eq!(
            (state("GDP state"), state("KV gather"), state("indexer scan"), state("head.lm (rescore)")),
            (100_663_296.0, 30_277_632.0, 7_435_560.0, 3_409_920.0)
        );
        close(ledger.tp1_bytes() / MB, 4_049.7, 0.05, "streamed MB");
        assert_eq!((ledger.launches, ledger.exchanges, ledger.payload_bytes), (526, 111, 2_994_688));
        close(ledger.tp1_ms(PRACTICAL_GB_S), 19.31, 0.006, "SPEC.md §4.3 step");

        // What both ranks read in full: the first ADR-009's list, 245.6 MB to the byte …
        let rescore = state("head.lm (rescore)");
        assert_eq!(ledger.both_bytes() - rescore, 245_626_152.0);
        close((ledger.both_bytes() - rescore) / MB, 245.7, 0.1, "the first ADR-009: read in full by both ranks");
        // … and the rescore, which it halved and which cannot be halved without an exchange.
        let rank = ledger.rank_bytes(0, Accounting::Exact);
        assert_eq!(rank, ledger.rank_bytes(1, Accounting::Exact));
        close((rank - rescore / 2.0) / MB, 2_147.7, 0.06, "the first ADR-009: MB a rank streams");
        close(rank / MB, 2_149.4, 0.06, "MB a rank streams, with the whole rescore");

        // The same step in the terms of the projection.
        let (step, adr) = (ledger.to_step(), projection::c1_k2());
        close(step.tp1_mb(), adr.tp1_mb(), 0.05, "TP = 1 MB");
        close(step.tp2_mb(), adr.tp2_mb() + rescore / 2.0 / MB, 0.06, "TP = 2 MB");
        assert_eq!((step.launches, step.exchanges, step.payload_bytes), (adr.launches, adr.exchanges, adr.payload_bytes));
        close(step.tokens_per_step, adr.tokens_per_step, 0.0005, "tokens per step");
        close(ledger.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK), 12.18, 0.015, "the first ADR-009: TP = 2 step");
    }

    #[test]
    fn the_ledgers_of_the_k0_steps_are_those_of_the_projection() {
        let plan = Plan::nemochonk_nano();
        for (shape, adr, tp2_ms, tok_s) in [(StepShape::C1_K0, projection::c1_k0(), 9.68, 103.3), (StepShape::C8_K0, projection::c8_k0(), 15.86, 504.5)] {
            let ledger = plan.ledger(&shape);
            let step = ledger.to_step();
            assert_eq!(ledger.family_tp1(Family::K13Head), 465_567_744.0, "{}: the full head", shape.name);
            close(step.tp1_mb(), adr.tp1_mb(), 0.1, shape.name);
            close(step.duplicated_mb, adr.duplicated_mb, 0.1, shape.name);
            close(step.tp2_mb(), adr.tp2_mb(), 0.1, shape.name);
            assert_eq!(
                (step.launches, step.exchanges, step.payload_bytes, step.tokens_per_step),
                (481.0, 101.0, adr.payload_bytes, adr.tokens_per_step),
                "{}",
                shape.name
            );
            let ms = ledger.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK);
            close(ms, tp2_ms, 0.006, shape.name);
            close(step.tokens_per_second(ms), tok_s, 0.06, shape.name);
        }
    }

    /// What the whole-line rule adds to the exact bytes, and where.
    #[test]
    fn whole_lines_cost_a_rank_32_mb_per_k2_step() {
        let plan = Plan::nemochonk_nano();
        let ledger = plan.ledger(&StepShape::C1_K2);
        let over = |name: &str| {
            let e = ledger.entries.iter().find(|e| e.name == name).unwrap();
            assert_eq!(e.rank_lines[0], e.rank_lines[1], "{name}");
            e.rank_lines[0] - e.rank_exact[0]
        };
        assert_eq!(
            (over("gdp.o_proj"), over("moe.latent_up"), over("mtp.moe.latent_up"), over("mtp.moe.experts")),
            (393_216.0, 344_064.0, 24_576.0, 983_040.0)
        );
        // 28 latent MoEs × 22.18 distinct experts × 49,152 B of S2 that the peer uses.
        close(over("moe.experts") / MB, 30.53, 0.01, "S2 of the routed experts");
        let total = ledger.rank_bytes(0, Accounting::Lines) - ledger.rank_bytes(0, Accounting::Exact);
        close(total / MB, 32.27, 0.01, "line overhead per rank");
        // Every other entry is line-exact.
        let others: f64 = ledger
            .entries
            .iter()
            .filter(|e| !["gdp.o_proj", "moe.latent_up", "mtp.moe.latent_up", "mtp.moe.experts", "moe.experts"].contains(&e.name))
            .map(|e| e.rank_lines[0] - e.rank_exact[0])
            .sum();
        assert_eq!(others, 0.0);
        let (exact, lines) = (ledger.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK), ledger.tp2_ms(Accounting::Lines, PRACTICAL_GB_S, &LINK));
        close(lines - exact, 0.143, 0.001, "ms per step");
        close(ledger.shape.tokens_per_step() * 1e3 / lines, 173.8, 0.1, "tok/s with whole lines");
        // With the hidden split the two ranks are the same: nobody sets the pace.
        assert_eq!(ledger.rank_bytes(0, Accounting::Pace), ledger.rank_bytes(0, Accounting::Lines));
    }

    #[test]
    fn the_mean_deviation_of_a_fair_split_is_exact() {
        // Against the definition, by enumeration.
        for n in 0u32..=24 {
            let mut binomial = 1f64;
            let mut mean = 0f64;
            for k in 0..=n {
                mean += binomial * (k as f64 - n as f64 / 2.0).abs();
                binomial = binomial * (n - k) as f64 / (k + 1) as f64;
            }
            close(binomial_mean_deviation(n as f64), mean / 2f64.powi(n as i32), 1e-12, &format!("n = {n}"));
        }
        close(binomial_mean_deviation(22.0), 1.8501, 0.0001, "22 experts");
        close(binomial_mean_deviation(512.0), (512.0 / (2.0 * std::f64::consts::PI)).sqrt(), 0.01, "the normal limit");
        // Where a power of two or a binomial coefficient of the definition is no FP64 number any more.
        for n in [2_047.0, 2_048.0, 5_000.5, 1e6] {
            let limit = (n / (2.0 * std::f64::consts::PI)).sqrt();
            close(binomial_mean_deviation(n) / limit, 1.0, 1.0 / n, &format!("n = {n}, relative to the normal limit"));
        }
        // ADR-009: "about 17 % mean imbalance" at 22.18 experts.
        let d = projection::distinct_experts(3.0);
        close(binomial_mean_deviation(d) / (d / 2.0), 0.17, 0.005, "relative to a rank's half");
    }

    /// The occupancy model gives the tiny fixture 8.08 of its 8 experts for a row that has two routes.
    #[test]
    fn a_step_streams_no_more_experts_than_there_are_or_than_it_routes_to() {
        let tiny = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        assert_eq!([0, 1, 2, 3, 4, 5, 1_000].map(|rows| tiny.distinct_experts(rows)), [0.0, 2.0, 4.0, 6.0, 8.0, 8.0, 8.0]);
        let experts = tiny.tensor("moe.experts");
        for slots in [1, 8] {
            let ledger = tiny.ledger(&StepShape { name: "fixture", slots, drafts: 0, head: Head::Full, context: 0 });
            let streamed = ledger.entries.iter().find(|e| e.name == "moe.experts").unwrap().tp1;
            assert!(streamed <= (experts.count as u64 * experts.bytes) as f64, "{slots} rows stream {streamed} of {} bytes", experts.bytes);
        }
        // The model it was made for is not touched by it.
        let nano = Plan::nemochonk_nano();
        for rows in 0..=512 {
            assert_eq!(nano.distinct_experts(rows), projection::distinct_experts(rows as f64), "{rows} rows");
        }
    }

    /// A draft step of the fixture streamed all eight experts of its drafter. Its one row routes to two.
    #[test]
    fn a_draft_step_streams_no_more_experts_than_its_rows_route_to() {
        let tiny = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        assert_eq!([0, 1, 3, 4, 5, 1_000].map(|slots| tiny.draft_experts(slots)), [0.0, 2.0, 6.0, 8.0, 8.0, 8.0]);
        let record = record_bytes(tiny.tensor("mtp.moe.experts").format, &tiny.geometry) as f64;
        for (slots, drafts, records) in [(1, 1, 2.0), (1, 2, 4.0), (3, 2, 12.0), (8, 1, 8.0)] {
            let ledger = tiny.ledger(&StepShape { name: "fixture", slots, drafts, head: Head::Full, context: 0 });
            let streamed = ledger.entries.iter().find(|e| e.name == "mtp.moe.experts").unwrap().tp1;
            assert_eq!(streamed, records * record, "{slots} rows, {drafts} draft steps");
        }
        // The model it was made for is not touched by it: ten routes a row, of 512 experts.
        let nano = Plan::nemochonk_nano();
        assert_eq!([1, 4, 51, 52, 1_000].map(|slots| nano.draft_experts(slots)), [10.0, 40.0, 510.0, 512.0, 512.0]);
        let streamed = |shape: &StepShape| nano.ledger(shape).entries.iter().find(|e| e.name == "mtp.moe.experts").unwrap().tp1;
        let record = record_bytes(nano.tensor("mtp.moe.experts").format, &nano.geometry) as f64;
        assert_eq!(streamed(&StepShape::C1_K2), 2.0 * 10.0 * record);
    }

    /// Expert-parallel against tensor-parallel routed experts: the same mean bytes, another slower rank.
    #[test]
    fn whole_experts_trade_the_scale_lines_for_an_imbalance() {
        let shape = StepShape::C1_K2;
        let hidden = Plan::nemochonk_nano().ledger(&shape);
        let by_id = Plan::new(Geometry::NEMOCHONK_NANO, MoeSplit::ExpertsById).ledger(&shape);
        let balanced = Plan::new(Geometry::NEMOCHONK_NANO, MoeSplit::ExpertsBalanced).ledger(&shape);
        // The exact bytes are the same in all three: half of the routed experts per rank.
        for ledger in [&by_id, &balanced] {
            close(ledger.rank_bytes(0, Accounting::Exact), hidden.rank_bytes(0, Accounting::Exact), 1.0, "exact bytes");
            assert_eq!(ledger.tp1_bytes(), hidden.tp1_bytes());
        }
        let pace = |ledger: &Ledger| ledger.rank_bytes(0, Accounting::Pace) / MB;
        let exact = hidden.rank_bytes(0, Accounting::Exact) / MB;
        // The pace if every interval went at the speed of its slower rank (a bound; the simulator
        // of `overlap` has the link absorb most of an imbalance). Hidden split: the S2 lines.
        // By id: 28 blocks whose slower rank has 1.865 experts more than half. Balanced: half an
        // expert more in the blocks with an odd count.
        close(pace(&hidden) - exact, 32.27, 0.01, "hidden split over the exact bytes");
        close(pace(&by_id) - exact, 0.76 + 28.0 * 1.865 * 1.769_472 + 2.0 * 1.2305 * 3.342_336, 0.1, "by id over the exact bytes");
        close(pace(&balanced) - exact, 0.76 + 28.0 * 0.25 * 1.769_472, 0.01, "balanced over the exact bytes");
        let ms = |ledger: &Ledger| ledger.tp2_ms(Accounting::Pace, PRACTICAL_GB_S, &LINK);
        assert!(ms(&balanced) < ms(&hidden) && ms(&hidden) < ms(&by_id), "{} < {} < {}", ms(&balanced), ms(&hidden), ms(&by_id));
        close(ms(&by_id) - ms(&hidden), 0.305, 0.005, "by id against the hidden split, ms");
        close(ms(&hidden) - ms(&balanced), 0.085, 0.005, "the hidden split against balanced experts, ms");
        // The price of balanced experts is that a rank may need any expert, at any time.
        let g = Geometry::NEMOCHONK_NANO;
        let (h, b) = (Plan::nemochonk_nano(), Plan::new(g, MoeSplit::ExpertsBalanced));
        assert_eq!(b.in_view(0).exact - h.in_view(0).exact, (25_367_150_592 + 1_711_276_032) / 2);
        assert_ne!(h.digest(), b.digest());
    }

    #[test]
    fn exchange_points_and_what_they_carry() {
        let plan = Plan::nemochonk_nano();
        let k2 = plan.exchange_points(&StepShape::C1_K2);
        let k0 = plan.exchange_points(&StepShape::C1_K0);
        assert_eq!((k0.len(), k2.len()), (101, 111));
        assert!(k2.iter().enumerate().all(|(i, p)| p.point == i));
        // The trunk's points keep their place when the draft steps are added.
        assert!(k0.iter().zip(&k2).all(|(a, b)| (a.point, a.site, a.block, a.width) == (b.point, b.site, b.block, b.width)));
        let count = |points: &[ExchangePoint], site| points.iter().filter(|p| p.site == site).count();
        assert_eq!((count(&k2, Site::GdpMixer), count(&k2, Site::DsaMixer), count(&k2, Site::MlpUpdate)), (32, 8, 4));
        assert_eq!((count(&k2, Site::MoeLatent), count(&k2, Site::MoeUpdate), count(&k2, Site::HeadCandidates)), (28, 28, 1));
        assert_eq!((count(&k2, Site::Eagle), count(&k2, Site::DraftCandidates)), (2, 2));
        // ADR-009 first had 72 × 36,864 + 28 × 9,216 + 1,536 + 2 × 40,448 B.
        let bytes = |points: &[ExchangePoint]| points.iter().map(|p| p.bytes()).sum::<u64>();
        assert_eq!(bytes(&k2), 72 * 36_864 + 28 * 9_216 + 1_536 + 2 * 40_448);
        assert_eq!((bytes(&k0), bytes(&plan.exchange_points(&StepShape::C8_K0))), (971_264, 7_770_112));
        assert_eq!(
            k2[100],
            ExchangePoint { point: 100, site: Site::HeadCandidates, block: None, draft: None, collective: Collective::AllGather, rows: 3, width: 128 }
        );
        // Blocks 0 and 1 have two points each, block 2 one; block 3 is the first with a latent MoE.
        assert_eq!(
            (k2[5].site, k2[5].block, k2[6].site, k2[6].values(), k2[7].site, k2[7].values()),
            (Site::DsaMixer, Some(3), Site::MoeLatent, 2_304, Site::MoeUpdate, 9_216)
        );
        // 45 of 101 and 51 of 111 exchanges are the last of their block, the head merge or one
        // of the three of a draft step that nothing can hide.
        assert_eq!((plan.hard_exchanges(&StepShape::C1_K0), plan.hard_exchanges(&StepShape::C1_K2)), (45, 51));
        assert_eq!((plan.launches(&StepShape::C1_K0), plan.launches(&StepShape::C1_K2)), (481, 526));
        let draft: u32 = [Stage::DraftEagle, Stage::DraftMixer, Stage::DraftRouted, Stage::DraftLatentUp, Stage::DraftShared, Stage::DraftHead]
            .iter()
            .map(|&s| stage_launches(s))
            .sum();
        assert_eq!(draft, DRAFT_STEP_LAUNCHES);
    }

    /// What [`crate::step`] needs on top of the exchanges that ADR-009 first had: the same points
    /// in the same order, some of them wider.
    #[test]
    fn the_exchanges_as_run_carry_two_sums_and_the_window_of_the_first_draft() {
        let (written, run) = (Plan::nemochonk_nano(), Plan::nemochonk_nano().as_run());
        let points = written.exchange_points(&StepShape::C1_K2);
        let wider = run.exchange_points(&StepShape::C1_K2);
        assert_eq!(points.len(), wider.len());
        for (a, b) in points.iter().zip(&wider) {
            assert_eq!((a.point, a.site, a.block, a.draft, a.collective), (b.point, b.site, b.block, b.draft, b.collective));
            let factor = match (a.site, a.draft) {
                (Site::MoeUpdate | Site::DraftUpdate, _) => 2,
                (Site::Eagle | Site::DraftMixer, Some(0)) => 3,
                _ => 1,
            };
            assert_eq!(b.bytes(), factor * a.bytes(), "{:?} of draft {:?}", a.site, a.draft);
        }
        let bytes = |plan: &Plan, shape: &StepShape| plan.exchange_points(shape).iter().map(|p| p.bytes()).sum::<u64>();
        // A sum more in 28 blocks and in both draft steps, and two rows more twice in the first.
        assert_eq!(bytes(&run, &StepShape::C1_K2), 2_994_688 + 28 * 36_864 + 2 * 12_288 + 2 * 24_576);
        assert_eq!(bytes(&run, &StepShape::C1_K2), 4_100_608);
        assert_eq!((bytes(&run, &StepShape::C1_K0), bytes(&run, &StepShape::C8_K0)), (1_315_328, 10_522_624));
        assert_eq!((run.ledger(&StepShape::C1_K2).payload_bytes, written.ledger(&StepShape::C1_K2).payload_bytes), (4_100_608, 2_994_688));
        // Nothing moves on either rank but the mailboxes, and a peer with the other exchanges is another plan.
        assert_eq!((&run.tensors, run.state()), (&written.tensors, written.state()));
        // 28 areas of 16 rows, two of 2 rows, and 14 rows more in the two of the first draft; two
        // banks, to send and to receive.
        assert_eq!(run.exchange_window_bytes(&Deployment::DEFAULT), 62_812_160 + 4 * (28 * 16 + 2 * 2 + 2 * 14) * 12_288);
        // A draft for each of eight slots, as the engine's batches make since 2026-12-22, adds 6 rows to
        // what carries a row per slot: latent sum, two sums and candidates, and the second Eagle and mixer.
        let eight = Deployment { max_draft_rows: 8, ..Deployment::DEFAULT };
        let more = 4 * 6 * (2 * (3_072 + 24_576 + 512) + 2 * 12_288);
        assert_eq!(run.exchange_window_bytes(&eight), (run.exchange_window_bytes(&Deployment::DEFAULT) + more).next_multiple_of(4096));
        assert_eq!(run.exchange_window_bytes(&eight), 88_346_624);
        assert_ne!(run.digest(), written.digest());
    }

    #[test]
    fn state_is_cut_by_head_or_kept_on_both_ranks() {
        let plan = Plan::nemochonk_nano();
        let s = plan.state();
        assert_eq!((s.gdp_recurrent_per_mixer, s.gdp_conv_per_mixer, s.gdp_slot_bytes), (786_432, 101_376, 28_409_856));
        // A rank's half of the GDP state is 14.2 MB with the convolution windows that a
        // checkpoint record holds (ARCHITECTURE.md §8: 887,808 B per mixer). ADR-009 first
        // mirrored "12.6 MB per slot": the recurrent part alone.
        assert_eq!((s.gdp_rank_bytes, s.gdp_rank_recurrent_bytes), (14_204_928, 12_582_912));
        close(s.gdp_rank_recurrent_bytes as f64 * 8.0 / 98e9 * 1e3, 1.03, 0.005, "ms of one rail for the recurrent part");
        close(s.gdp_rank_bytes as f64 * 8.0 / 98e9 * 1e3, 1.16, 0.005, "ms of one rail per whole half");
        assert_eq!(s.kv_bytes_per_token, 5_940);
    }

    /// The indexer scan grows with the context and both ranks read all of it (ADR-009, Consequences).
    #[test]
    fn a_long_context_costs_both_ranks_the_whole_scan() {
        let plan = Plan::nemochonk_nano();
        for (context, scan_mb, adr_tps) in [(5_633u32, 7.4, 175.9), (131_072, 173.0, 165.9), (524_288, 692.1, 140.8)] {
            let ledger = plan.ledger(&StepShape { context, ..StepShape::C1_K2 });
            let scan: f64 = ledger.entries.iter().filter(|e| e.name.starts_with("indexer scan")).map(|e| e.rank_exact[0]).sum();
            // Ten scans per step: eight DSA mixers and the drafter's, twice.
            close(scan / MB, scan_mb, 0.05, "MB of indexer keys per rank");
            assert_eq!(scan, 10.0 * context as f64 * 132.0);
            // The first ADR-009 halved the rescore; with that its figures follow.
            let rescore = ledger.entries.iter().find(|e| e.name == "head.lm (rescore)").unwrap().tp1;
            let ms = ledger.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK) - rescore / 2.0 / MB / PRACTICAL_GB_S;
            close(ledger.shape.tokens_per_step() * 1e3 / ms, adr_tps, 0.06, &format!("tok/s at {context} tokens"));
        }
    }

    /// ARCHITECTURE.md §6 for one engine, and for the two ranks.
    #[test]
    fn the_memory_plan_of_each_rank() {
        let plan = Plan::nemochonk_nano();
        let f = plan.footprint(&Deployment::DEFAULT);
        let item = |what: &str| *f.items.iter().find(|i| i.what.starts_with(what)).unwrap();
        assert_eq!(
            item("artifact"),
            FootprintItem { what: "artifact (.splug, mapped)", tp1: 31_794_925_568, leader: 31_794_925_568, follower: 31_794_925_568 }
        );
        assert_eq!(item("KV arenas").follower, 6_228_541_440);
        assert_eq!((item("GDP state rings").tp1, item("GDP state rings").leader, item("GDP state rings").follower), (909_115_392, 909_115_392, 454_557_696));
        assert_eq!((item("GDP checkpoints").leader, item("GDP checkpoints").follower), (151 * 28_409_856, 0));
        assert_eq!(item("GDP mirror").leader, 8 * 2 * 14_204_928);
        assert_eq!((plan.exchange_window_bytes(&Deployment::DEFAULT), item("exchange window").tp1), (62_812_160, 0));
        assert_eq!(f.leader() - f.tp1(), 8 * 2 * 14_204_928 + 62_812_160, "what TP = 2 adds on the leader");
        assert_eq!(f.tp1() - f.follower(), 454_557_696 + 151 * 28_409_856 - 62_812_160, "what the follower does without");
        // Of the 31.75 GB of tensors a rank's graphs touch 16.78 GB (17.51 GB in whole lines).
        assert_eq!(f.tensor_bytes, 31_754_837_438);
        assert_eq!(f.in_view[0], f.in_view[1]);
        assert_eq!(f.in_view[0].exact, 16_782_443_966);
        close(f.in_view[0].lines as f64 / 1e9, 17.51, 0.01, "GB of whole lines in a rank's view");
    }

    #[test]
    fn a_model_without_gdp_mixers_has_nothing_to_mirror_or_to_checkpoint() {
        let plan = Plan::new(Geometry { pattern: "*E*-", ..Geometry::TINY_FIXTURE }, MoeSplit::Hidden);
        let f = plan.footprint(&Deployment::DEFAULT);
        for what in ["GDP state rings", "GDP checkpoints", "GDP mirror regions"] {
            let item = f.items.iter().find(|i| i.what == what).unwrap();
            assert_eq!((item.tp1, item.leader, item.follower), (0, 0, 0), "{what}");
        }
        assert!(f.leader() > f.tp1() && f.leader() == f.follower(), "the exchange window is all that TP = 2 adds");
    }

    #[test]
    fn the_plan_is_a_function_of_the_geometry() {
        let (a, b) = (Plan::nemochonk_nano(), Plan::nemochonk_nano());
        assert_eq!(a, b);
        assert_eq!(a.digest(), b.digest());
        // A different cut, or a different model, is a different digest.
        let mut wider = Geometry::NEMOCHONK_NANO;
        wider.dsa_top_k = 4_096;
        assert_ne!(Plan::new(wider, MoeSplit::Hidden).digest(), a.digest());
        assert_ne!(Plan::new(Geometry::NEMOCHONK_NANO, MoeSplit::ExpertsById).digest(), a.digest());
        let mut cut = a.clone();
        let Split::Rows(runs) = &mut cut.tensors.iter_mut().find(|t| t.role == "dsa.qkv_proj").unwrap().split else { panic!() };
        runs[1].halved = true;
        assert_ne!(cut.digest(), a.digest());
        // Pinned: a change of the plan must be a decision.
        assert_eq!(format!("{:016x}", a.digest()), "8eb5634589238883");
    }

    /// The plan of the tiny fixture, whose heads are smaller than a tile and whose `gdp.o_proj`
    /// has one group of columns: the cut lies between heads and between tiles all the same.
    #[test]
    fn the_plan_of_the_tiny_fixture_cuts_between_heads_and_between_tiles() {
        let plan = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        let g = &plan.geometry;
        assert_eq!((g.blocks().len(), g.gdp_parts(), g.kv_row_bytes(), g.indexer_key_bytes()), (2, [64, 192, 96, 32], 72, 20));
        let wqkv = plan.tensor("gdp.wqkv_gate");
        assert_eq!(wqkv.rank_rows(0), [0..32, 64..160, 256..304, 352..368]);
        assert_eq!(wqkv.rank_rows(1), [32..64, 160..256, 304..352, 368..384]);
        let o_proj = plan.tensor("gdp.o_proj");
        // One group: 256 B of codes per tile are cut, 32 B of scales and 8 B of zero points are not.
        assert_eq!((o_proj.bytes, o_proj.both(g)), (4 * 384, 4 * 40));
        for rank in 0..RANKS {
            assert_eq!(o_proj.view(rank, g), View { exact: 4 * (128 + 40), lines: 4 * (128 + 128) }, "rank {rank}");
        }
        assert_eq!(o_proj.rank_columns(1), 16..32);
        let points = |drafts| plan.exchange_points(&StepShape { name: "fixture", slots: 1, drafts, head: Head::Full, context: 0 });
        assert_eq!((points(0).len(), points(2).len()), (6, 16));
        assert_ne!(plan.digest(), Plan::nemochonk_nano().digest());
    }

    #[test]
    #[should_panic(expected = "gdp.wqkv_gate: half of a run of 48 rows is not whole tiles")]
    fn a_cut_inside_a_tile_is_refused() {
        // Four queries of 12 rows: the cut lies between two heads, at row 24.
        let mut odd = Geometry::TINY_FIXTURE;
        odd.gdp_key_dim = 12;
        let _ = Plan::new(odd, MoeSplit::Hidden);
    }

    #[test]
    #[should_panic(expected = "moe.experts: half of 64 hidden units is not whole blocks of 64")]
    fn a_cut_inside_a_block_of_the_rotation_is_refused() {
        let mut narrow = Geometry::TINY_FIXTURE;
        narrow.moe_hidden = 64;
        let _ = Plan::new(narrow, MoeSplit::Hidden);
    }

    #[test]
    #[should_panic(expected = "dsa.qkv_proj: 15 units of 256 rows cannot be cut in two")]
    fn a_head_count_that_does_not_halve_is_refused() {
        let mut odd = Geometry::NEMOCHONK_NANO;
        odd.dsa_query_heads = 15;
        let _ = Plan::new(odd, MoeSplit::Hidden);
    }
}

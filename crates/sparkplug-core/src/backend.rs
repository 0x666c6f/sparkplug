//! The kernel-call seam S2: `Backend`, `KernelCall` and the `#[repr(C)]` mirrors of
//! `crates/sparkplug-cuda/include/sparkplug_cuda.h` (ARCHITECTURE.md §3.6, §5).
//!
//! Every pointer field is a device address stored as `u64` (`Dev`), so the structs are plain old
//! data on every 64-bit host and `Send`. Sizes and field offsets are asserted at compile time below
//! and checked against the C header by `sparkplug-cuda`'s ABI test.
use crate::backend_v3::{V3Call, V3Op};
use crate::error::BackendError;
use crate::geometry::GdpGeom;
use crate::picture::{PictureInput, PictureSpec};
use crate::weights::{HostRegion, TensorFormat};

pub mod lanes;

/// A device address (`void*` in the C header). 0 is NULL.
pub type Dev = u64;

pub const SPK_ABI_VERSION: u32 = 2;

pub const SPK_OK: i32 = 0;
pub const SPK_E_CUDA: i32 = 1;
pub const SPK_E_UNSUPPORTED: i32 = 2;
pub const SPK_E_OOM: i32 = 3;
pub const SPK_E_INVALID: i32 = 4;
pub const SPK_E_CAPTURE: i32 = 5;
pub const SPK_E_FAULT: i32 = 6;

pub const SPK_REG_MAPPED: u32 = 1;
pub const SPK_REG_READ_ONLY: u32 = 2;
pub const SPK_MEM_STATE: u32 = 0;
pub const SPK_MEM_SCRATCH: u32 = 1;
pub const SPK_MEM_CONTROL: u32 = 2;
/// Pinned host memory with a device alias (`cudaHostAlloc(cudaHostAllocMapped)`): the token /
/// output readback staging buffer (ARCHITECTURE.md §5.3).
pub const SPK_MEM_STAGING: u32 = 3;
pub const SPK_ADVISE_READ_MOSTLY: u32 = 1;

/// Largest `--max-concurrency`.
pub const SPK_MAX_BATCH: u32 = 16;
/// The most entries (decoding slots) one step program runs on the device (a backend says what it
/// takes: `DeviceCaps::step_entries`). A program of B entries runs B · E rows, E per entry, entry
/// by entry. The families that touch only rows (K02–K04, K06–K08) see a
/// longer window. The others take `entry_rows` = E: row r is row `r % E` of the window of entry
/// `r / E`, whose control block and slot record are elements `r / E` of the arrays at `ctl` and
/// `slot`. `entry_rows` = 0 — a program of one entry — is every row of the one block and record.
pub const SPK_MAX_ENTRIES: u32 = 16;
/// The most rows of one step program, all entries' windows together: what the kernels of a batch
/// stage. Sixteen entries of two rows, or four of eight (`engine::plan_steps` keeps to it, or to
/// what another backend says: [`Backend::max_program_rows`]).
pub const SPK_STEP_ROWS: u32 = 32;
const _: () = assert!(SPK_FULL_K_ENTRIES < SPK_MAX_ENTRIES && SPK_MAX_ENTRIES <= SPK_MAX_BATCH);
const _: () = assert!(SPK_STEP_ROWS >= 2 * SPK_MAX_ENTRIES);
/// The most entries of a step program that drafts at the requests' K. In a larger one the rows of a
/// second draft cost more than its tokens bring (ADR-003), and every entry gets one draft.
pub const SPK_FULL_K_ENTRIES: u32 = 3;
/// Size of the pinned host staging buffer for zero-jitter token / output readback.
pub const SPK_STAGING_BYTES: u64 = 16 << 20;

pub const SPK_ROWS_ALL: u32 = 0;
pub const SPK_ROWS_COMMIT: u32 = 1;

pub const SPK_RN_WRITE: u32 = 1;
pub const SPK_RN_READ_A: u32 = 2;
pub const SPK_RN_READ_B: u32 = 4;
pub const SPK_RN_PLAIN: u32 = 8;
/// M2, with `SPK_RN_PLAIN`: a second plain input (`update`) is normed with `weight_b` and the two
/// normed rows are stored side by side, `out_a[r] = [norm_a(plain_in[r]) ‖ norm_b(update[r])]`
/// (`2 · d_model` values per row): the input of the drafter's `eagle` projection in one launch.
pub const SPK_RN_PAIR: u32 = 16;
/// With `SPK_RN_WRITE`: the update of row r is `BF16(plain_in[r] + update[r])`, `plain_in` an f32
/// row (`SPK_EPI_F32`) and `update` a BF16 one, added in f32 and rounded once — what a K03 launch
/// with `SPK_EPI_ADD_BF16` would have stored. The two addends may come from different lanes.
pub const SPK_RN_SUM: u32 = 32;
/// Standalone EAGLE-3 capture. Unit-normalize BF16 plain_in into out_a, already
/// offset to the selected third of the first row. Output pitch is 3 · d_model.
pub const SPK_RN_TAP: u32 = 64;

pub const SPK_EPI_NONE: u32 = 0;
pub const SPK_EPI_CLAMPED_RELU2_BF16: u32 = 1;
pub const SPK_EPI_ADD_BF16: u32 = 2;
pub const SPK_EPI_WHT64_HALF: u32 = 3;
pub const SPK_EPI_F32: u32 = 4;
/// M0 addition: store FP16 without rotation (the latent input of the MXFP4 experts, K08).
pub const SPK_EPI_HALF: u32 = 5;
/// Dense GQA addition, reference backend only (the CUDA K03 refuses an epilogue it does not know):
/// the up projection of a SwiGLU MLP times the SiLU of its gate, `y[r] = silu(add[r]) ⊙ (W · x[r])`,
/// stored BF16. `add` holds the BF16 gate rows (`N` values per row); the SiLU is taken in f32 of
/// the BF16 gate and the product is rounded once.
pub const SPK_EPI_SWIGLU_BF16: u32 = 6;
/// EAGLE-3 fusion over all rows. Round the projection to BF16 before adding fin.
pub const SPK_EPI_ADD_ROUNDED_BF16: u32 = 7;

pub const SPK_DSA_APPEND: u32 = 1;
pub const SPK_DSA_TOPK: u32 = 2;
/// M2, with `SPK_DSA_APPEND`: the two indexer norms are the rows of one `[2, d_model + idx_dim]`
/// tensor (`MTP_IDX_NORMS`: the weights `q ‖ k`, then the biases `q ‖ k`). `q_norm` points at it
/// and `k_norm` at its element `d_model`; each bias is `d_model + idx_dim` values after its weight.
pub const SPK_DSA_PACKED_NORMS: u32 = 4;
/// An operation of its own, for a drafter's pass `j ≥ 1` that has no indexer: one row per entry, at
/// `ctl->position + start_position` (`from_ctl == 1`, `start_position = j − 1`). It writes the row's
/// KV row from `qkv`, and no indexer key, `head_w` or `x_ln`. Into `sel` — i32
/// `[entries, topk + SPK_DSA_EXTRA]` — it writes the positions the entry's commit row selected, row
/// `ctl->commit_row` of the entry's `window` rows in `x` (i32 `[entries · window, topk]`, what
/// `SPK_DSA_TOPK` left before K14 verified the window), then the positions of the drafts so far,
/// `ctl->position … ctl->position + j − 1`, then −1. While `position + j <= topk` that is what `SPK_DSA_TOPK`
/// selects: every position the row sees.
pub const SPK_DSA_EXTEND: u32 = 8;
/// The slots `SPK_DSA_EXTEND` adds to a selection: a chunk of K12, more than a window has drafts.
pub const SPK_DSA_EXTRA: u32 = 32;

pub const SPK_HEAD_SCREEN: u32 = 1;
pub const SPK_HEAD_RESCORE: u32 = 2;
pub const SPK_HEAD_FULL: u32 = 4;
pub const SPK_HEAD_ARGMAX: u32 = 8;
/// The draft-head screen draws the draft of an entry whose control block names draft records
/// (`SpkStepCtl::draft_records`) instead of taking the argmax, and writes what it drew from into them
/// ([`crate::sampled_drafts`]). An entry without records gets the argmax, as without the bit.
pub const SPK_HEAD_DRAW: u32 = 16;
/// `SpkHeadArgs::reserved` of a K13 call on the MTP draft head: with `SPK_HEAD_SCREEN` it is the
/// draft-head screen of lever L1 (`spk_m2_draft_head_screen` of sparkplug_m2.h on the device,
/// [`crate::reference::k13::draft_screen`] on the CPU), not the LM head's screen.
pub const SPK_M2_HEAD_DRAFT: u32 = 1;
/// That screen's blocks on the device, and the f32 of scratch it keeps behind each row of
/// `approx`: the rows are `vocab + SPK_M2_SCREEN_BLOCKS` values apart (sparkplug_m2.h).
pub const SPK_M2_SCREEN_BLOCKS: u32 = 64;
/// The id of no draft: what the draft screen proposes without a candidate, and the terminator of
/// its candidate list (`SPK_NO_DRAFT` of sparkplug_m2.h).
pub const SPK_NO_DRAFT: u32 = 0xFFFF_FFFF;

pub const SPK_SV_SAMPLE: u32 = 1;
pub const SPK_SV_VERIFY: u32 = 2;
/// With `SPK_SV_SAMPLE` over a screened head's candidates: a row whose draft the entry's draft records
/// vouch for is sampled by the residual rule against that draft ([`crate::sampled_drafts`]); any other
/// row as without the bit.
pub const SPK_SV_COUPLED: u32 = 4;
/// M2: the most tokens K14 keeps under `min_p` when it draws at a temperature above 0 — the
/// working set of the device kernel. A row that keeps more takes the greedy token and sets
/// `CTL_SCREEN_OVERFLOW`; the engine then samples the step on the host, which has no limit.
/// `SpkSampleArgs.cap`, when K14 draws from the logits and it is not 0, lowers the limit.
pub const SPK_SV_KEEP_MAX: u32 = 2048;

/// `flags_in` bit requesting per-token confidence from the screened MTP head.
pub const CTL_IN_DRAFT_CONFIDENCE: u32 = 1 << 1;

/// `flags_out` bits of the step control block.
pub const CTL_SCREEN_OVERFLOW: u32 = 1;
pub const CTL_STOP_HIT: u32 = 2;
pub const CTL_NUMERIC_FAULT: u32 = 4;

/// Device attributes read by `spk_rt_probe` (WEIGHT_FORMAT.md §7.2).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpkDeviceInfo {
    pub abi_version: u32,
    pub cc_major: u32,
    pub cc_minor: u32,
    pub sm_count: u32,
    pub total_mem_bytes: u64,
    pub integrated: u32,
    pub can_map_host_memory: u32,
    pub unified_addressing: u32,
    pub host_register_supported: u32,
    pub host_register_read_only_supported: u32,
    pub can_use_host_pointer_for_registered_mem: u32,
    pub pageable_memory_access: u32,
    pub pageable_uses_host_page_tables: u32,
    pub concurrent_managed_access: u32,
    pub direct_managed_mem_access_from_host: u32,
    pub reserved: [u32; 6],
    pub name: [u8; 64],
}

/// A stored weight tensor: the fields of a TensorDesc a kernel needs.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkWeight {
    pub dev: Dev,
    pub bytes: u64,
    pub format: u32,
    pub n: u32,
    pub k: u32,
    pub group: u32,
    pub tile_rows: u32,
    pub reserved: u32,
    pub stride_bytes: u64,
    pub sub_offsets: [u64; 4],
    /// The WHT64 sign mask of W25 experts. For MXFP4 experts 0, or the device address of their S2
    /// planes ([`Backend::s2_pack`]): K08 then reads the scales from those; or `SPK_AUX_W2_*`. For
    /// MXFP4_S2 experts, whose records have the packed scales in them, the offset of those in a record.
    pub aux: u64,
}

/// What [`Backend::s2_pack`] found in a tensor of MXFP4 experts (`SpkS2Stats` of sparkplug_s2.h).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkS2Stats {
    pub experts: u32,
    /// Rows of W1 and of W2 that keep their original exponents: they span more than 3.
    pub w1_far: u32,
    pub w2_far: u32,
    /// The most such rows of W1 in one expert, whose plane has room for 1,674.
    pub most_w1_far: u32,
    /// Exponents that did not read back as they were.
    pub changed: u32,
    /// 1: every scale reads back, and every far row found room.
    pub usable: u32,
}
const _: () = assert!(std::mem::size_of::<SpkS2Stats>() == 24);

/// [`SpkWeight::aux`] of MXFP4 experts whose W2 is stored by column ([`Backend::w2_columns`]): of a tensor without a
/// crowded tile, and of one that has some.
pub const SPK_AUX_W2_COLUMNS: u64 = 1;
pub const SPK_AUX_W2_CROWDED: u64 = 2;

/// What [`Backend::w2_columns`] found in a tensor of MXFP4 experts (`SpkColumnsStats` of sparkplug_columns.h).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkColumnsStats {
    pub experts: u32,
    /// Rows of W2 whose exponents span more than 3: they keep them as bytes.
    pub far_rows: u32,
    /// Tiles of 256 rows with so many of those that all their rows keep them as bytes.
    pub crowded: u32,
    /// `SPK_AUX_W2_*`, what the tensor is now. 0: nothing was written.
    pub aux: u32,
}
const _: () = assert!(std::mem::size_of::<SpkColumnsStats>() == 16);

/// The 512-byte step control block (ARCHITECTURE.md §5.3).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpkStepCtl {
    pub request_seed: u64,
    pub position: u64,
    pub rows: u32,
    pub k_drafts: u32,
    pub window_ids: [u32; 8],
    pub slot_of_row: [u32; 8],
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub sampler_mode: u32,
    pub n_stop_ids: u32,
    pub stop_ids: [u32; 16],
    pub context_len: u64,
    pub ring_base: u32,
    pub flags_in: u32,
    /// The slot this block drives (never implicitly 0).
    pub slot_id: u32,
    /// Entry of this block in the batch view; 0 on the B = 1 fast path.
    pub batch_index: u32,
    /// Device address of the `SpkBatchView` of a multi-slot step; 0 (NULL) = the B = 1 fast path.
    pub batch: Dev,
    pub pad0: [u8; 32],
    /// Sampled drafts (`sampled_drafts`): the device address of this slot's draft records, or 0 for
    /// greedy drafts and K14's plain draw.
    pub draft_records: Dev,
    /// The drafter's temperature for a sampled draft.
    pub draft_temperature: f32,
    /// Which of the two generations of the records the last drafts are in. The draft head moves it.
    pub draft_gen: u32,
    pub n_emit: u32,
    pub n_acc: u32,
    pub emit_ids: [u32; 8],
    pub next_drafts: [u32; 8],
    pub commit_row: u32,
    pub flags_out: u32,
    pub prev_position: u64,
    pub cand_count: [u32; 8],
    pub active_routes: u32,
    pub prev_ring_base: u32,
    pub pad1: [u8; 100],
    /// For `window_ids[1 + j]`, the winning softmax probability over the exact L1 candidates.
    /// Zero means unavailable. K14 clears these before the next drafts are made.
    pub draft_confidence: [f32; 7],
}

impl Default for SpkStepCtl {
    fn default() -> Self {
        SpkStepCtl {
            request_seed: 0,
            position: 0,
            rows: 0,
            k_drafts: 0,
            window_ids: [0; 8],
            slot_of_row: [0; 8],
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            sampler_mode: 0,
            n_stop_ids: 0,
            stop_ids: [0; 16],
            context_len: 0,
            ring_base: 0,
            flags_in: 0,
            slot_id: 0,
            batch_index: 0,
            batch: 0,
            pad0: [0; 32],
            draft_records: 0,
            draft_temperature: 0.0,
            draft_gen: 0,
            n_emit: 0,
            n_acc: 0,
            emit_ids: [0; 8],
            next_drafts: [0; 8],
            commit_row: 0,
            flags_out: 0,
            prev_position: 0,
            cand_count: [0; 8],
            active_routes: 0,
            prev_ring_base: 0,
            pad1: [0; 100],
            draft_confidence: [0.0; 7],
        }
    }
}

impl SpkStepCtl {
    pub const BYTES: usize = 512;
    /// Byte offset of `commit_row`: where a launch reads the commit row as a row index (K01).
    pub const COMMIT_ROW_OFFSET: u64 = std::mem::offset_of!(SpkStepCtl, commit_row) as u64;

    /// Byte offset of `window_ids[i]`: where the draft head writes draft `i` (`i ≥ 1`) and where
    /// the next draft pass reads it.
    pub const fn window_id_offset(i: usize) -> u64 {
        (std::mem::offset_of!(SpkStepCtl, window_ids) + 4 * i) as u64
    }

    /// Under [`SPK_GDP_FACTOR_COMMIT`], whether K09 stores the GDP state after row `r` of this
    /// block's window in full: row 0, which is always committed, and a state on the checkpoint
    /// grid, which the engine copies out.
    pub const fn stores_full(&self, r: u32) -> bool {
        r == 0 || (self.position + r as u64 + 1) % 64 == 0
    }

    /// Under [`SPK_GDP_FACTOR_COMMIT`], how many ring entries up to and including `ring_base` hold
    /// factors: the entry before them is the last one [`SpkStepCtl::stores_full`] kept whole among
    /// the rows `0 ..= commit_row` the step before committed. `ring_base` holds the state at
    /// `position`.
    pub fn factor_chain(&self) -> u32 {
        (0..self.commit_row).find(|&t| (self.position - t as u64) % 64 == 0).unwrap_or(self.commit_row)
    }

    pub fn to_bytes(&self) -> [u8; 512] {
        let mut out = [0u8; 512];
        let mut w = Writer { buf: &mut out, at: 0 };
        w.u64(self.request_seed);
        w.u64(self.position);
        w.u32(self.rows);
        w.u32(self.k_drafts);
        self.window_ids.iter().for_each(|&v| w.u32(v));
        self.slot_of_row.iter().for_each(|&v| w.u32(v));
        w.f32(self.temperature);
        w.f32(self.top_p);
        w.f32(self.min_p);
        w.u32(self.top_k);
        w.u32(self.sampler_mode);
        w.u32(self.n_stop_ids);
        self.stop_ids.iter().for_each(|&v| w.u32(v));
        w.u64(self.context_len);
        w.u32(self.ring_base);
        w.u32(self.flags_in);
        w.u32(self.slot_id);
        w.u32(self.batch_index);
        w.u64(self.batch);
        w.at += self.pad0.len();
        w.u64(self.draft_records);
        w.f32(self.draft_temperature);
        w.u32(self.draft_gen);
        w.u32(self.n_emit);
        w.u32(self.n_acc);
        self.emit_ids.iter().for_each(|&v| w.u32(v));
        self.next_drafts.iter().for_each(|&v| w.u32(v));
        w.u32(self.commit_row);
        w.u32(self.flags_out);
        w.u64(self.prev_position);
        self.cand_count.iter().for_each(|&v| w.u32(v));
        w.u32(self.active_routes);
        w.u32(self.prev_ring_base);
        w.at += self.pad1.len();
        self.draft_confidence.iter().for_each(|&v| w.f32(v));
        debug_assert_eq!(w.at, Self::BYTES);
        out
    }

    pub fn from_bytes(b: &[u8]) -> SpkStepCtl {
        assert!(b.len() >= 512);
        let mut r = Reader { buf: b, at: 0 };
        let mut c = SpkStepCtl { request_seed: r.u64(), position: r.u64(), rows: r.u32(), k_drafts: r.u32(), ..Default::default() };
        c.window_ids.iter_mut().for_each(|v| *v = r.u32());
        c.slot_of_row.iter_mut().for_each(|v| *v = r.u32());
        c.temperature = r.f32();
        c.top_p = r.f32();
        c.min_p = r.f32();
        c.top_k = r.u32();
        c.sampler_mode = r.u32();
        c.n_stop_ids = r.u32();
        c.stop_ids.iter_mut().for_each(|v| *v = r.u32());
        c.context_len = r.u64();
        c.ring_base = r.u32();
        c.flags_in = r.u32();
        c.slot_id = r.u32();
        c.batch_index = r.u32();
        c.batch = r.u64();
        r.at += c.pad0.len();
        c.draft_records = r.u64();
        c.draft_temperature = r.f32();
        c.draft_gen = r.u32();
        c.n_emit = r.u32();
        c.n_acc = r.u32();
        c.emit_ids.iter_mut().for_each(|v| *v = r.u32());
        c.next_drafts.iter_mut().for_each(|v| *v = r.u32());
        c.commit_row = r.u32();
        c.flags_out = r.u32();
        c.prev_position = r.u64();
        c.cand_count.iter_mut().for_each(|v| *v = r.u32());
        c.active_routes = r.u32();
        c.prev_ring_base = r.u32();
        r.at += c.pad1.len();
        c.draft_confidence.iter_mut().for_each(|v| *v = r.f32());
        c
    }
}

struct Writer<'a> {
    buf: &'a mut [u8],
    at: usize,
}
impl Writer<'_> {
    fn u32(&mut self, v: u32) {
        self.buf[self.at..self.at + 4].copy_from_slice(&v.to_le_bytes());
        self.at += 4;
    }
    fn u64(&mut self, v: u64) {
        self.buf[self.at..self.at + 8].copy_from_slice(&v.to_le_bytes());
        self.at += 8;
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
}
struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}
impl Reader<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.buf[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.buf[self.at..self.at + 8].try_into().unwrap());
        self.at += 8;
        v
    }
    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
}

/// The active slot as kernels see it (ARCHITECTURE.md §5.3).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkSlotView {
    pub kv_rows: [Dev; 16],
    pub index_keys: [Dev; 16],
    pub ring: Dev,
    pub capacity_tokens: u64,
    pub kv_layers: u32,
    pub ring_entries: u32,
    pub recurrent_bytes: u64,
    /// 0: position `p` is record `p` of `kv_rows[l]` and `index_keys[l]`. Else a table of `u32` with an entry
    /// for every [`SPK_KV_PAGE_SHIFT`] positions below `capacity_tokens`, and position `p` is record
    /// `table[p >> shift] << shift | p & mask` of both arrays, in every layer (ADR-017 §4).
    pub page_table: Dev,
}

/// A KV page is `1 << SPK_KV_PAGE_SHIFT` consecutive positions of a slot, in every KV layer.
pub const SPK_KV_PAGE_SHIFT: u32 = 8;
/// A page-table entry that names no page: K11 stores nothing at its positions, and K12 reads nothing there.
pub const SPK_KV_PAGE_UNMAPPED: u32 = 0xFFFF_FFFF;

impl SpkSlotView {
    pub const BYTES: usize = 296;

    pub fn to_bytes(&self) -> [u8; 296] {
        let mut out = [0u8; 296];
        let mut w = Writer { buf: &mut out, at: 0 };
        self.kv_rows.iter().for_each(|&v| w.u64(v));
        self.index_keys.iter().for_each(|&v| w.u64(v));
        w.u64(self.ring);
        w.u64(self.capacity_tokens);
        w.u32(self.kv_layers);
        w.u32(self.ring_entries);
        w.u64(self.recurrent_bytes);
        w.u64(self.page_table);
        out
    }

    pub fn from_bytes(b: &[u8]) -> SpkSlotView {
        let mut r = Reader { buf: b, at: 0 };
        let mut s = SpkSlotView::default();
        s.kv_rows.iter_mut().for_each(|v| *v = r.u64());
        s.index_keys.iter_mut().for_each(|v| *v = r.u64());
        s.ring = r.u64();
        s.capacity_tokens = r.u64();
        s.kv_layers = r.u32();
        s.ring_entries = r.u32();
        s.recurrent_bytes = r.u64();
        s.page_table = r.u64();
        s
    }
}

/// The slots of one multi-slot decode step (ARCHITECTURE.md §5.3, ADR-003). Lives in
/// `SPK_MEM_CONTROL` at an engine-lifetime address that every per-batch-size step graph bakes in;
/// the host rewrites it when the batch composition changes. Entry `b` drives slot `slot_ids[b]`
/// through `ctls[b]`; entries `≥ batch_size` up to `graph_batch` are padding the graph skips.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpkBatchView {
    /// B: decoding slots this step, 1 ..= `SPK_MAX_BATCH`.
    pub batch_size: u32,
    /// B of the captured graph that runs the step: 1, 2, 4, 8 or 16.
    pub graph_batch: u32,
    /// K for every slot of the step: at most 1 when `batch_size > SPK_FULL_K_ENTRIES`.
    pub k_drafts: u32,
    pub flags: u32,
    pub slot_ids: [u32; 16],
    /// `SpkStepCtl[SPK_MAX_BATCH]`, entry `b` for slot `slot_ids[b]`.
    pub ctls: Dev,
    /// `SpkSlotView[slots]`, indexed by slot id.
    pub slot_table: Dev,
    /// The `SpkStagingView` of the readback buffer.
    pub staging: Dev,
    pub pad: [u8; 152],
}

impl Default for SpkBatchView {
    fn default() -> Self {
        SpkBatchView { batch_size: 0, graph_batch: 0, k_drafts: 0, flags: 0, slot_ids: [0; 16], ctls: 0, slot_table: 0, staging: 0, pad: [0; 152] }
    }
}

impl SpkBatchView {
    pub const BYTES: usize = 256;

    pub fn to_bytes(&self) -> [u8; 256] {
        let mut out = [0u8; 256];
        let mut w = Writer { buf: &mut out, at: 0 };
        w.u32(self.batch_size);
        w.u32(self.graph_batch);
        w.u32(self.k_drafts);
        w.u32(self.flags);
        self.slot_ids.iter().for_each(|&v| w.u32(v));
        w.u64(self.ctls);
        w.u64(self.slot_table);
        w.u64(self.staging);
        out
    }

    pub fn from_bytes(b: &[u8]) -> SpkBatchView {
        let mut r = Reader { buf: b, at: 0 };
        let mut v = SpkBatchView { batch_size: r.u32(), graph_batch: r.u32(), k_drafts: r.u32(), flags: r.u32(), ..Default::default() };
        v.slot_ids.iter_mut().for_each(|x| *x = r.u32());
        v.ctls = r.u64();
        v.slot_table = r.u64();
        v.staging = r.u64();
        v
    }
}

/// The 16 MiB pinned host staging buffer (`SPK_MEM_STAGING`): the device appends one fixed-size
/// record per step (emitted ids, `n_emit`, flags per batch entry) and the host consumes them in
/// order, so token readback never waits on a pageable copy or a page fault.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpkStagingView {
    /// Pinned host address.
    pub host: Dev,
    /// Device alias of `host`.
    pub dev: Dev,
    /// `SPK_STAGING_BYTES`.
    pub bytes: u64,
    /// Records written (device).
    pub write_seq: u64,
    /// Records consumed (host).
    pub read_seq: u64,
    pub record_bytes: u32,
    /// `bytes / record_bytes`.
    pub records: u32,
    pub pad: [u8; 16],
}

impl SpkStagingView {
    pub const BYTES: usize = 64;
}

/// K01 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkEmbedGatherArgs {
    pub ctl: Dev,
    /// NULL → `ctl->window_ids`.
    pub ids: Dev,
    pub table: SpkWeight,
    /// BF16 [rows, 3, d]; may be NULL.
    pub streams: Dev,
    /// BF16 [rows, d]; may be NULL.
    pub plain: Dev,
    pub rows: u32,
    pub d_model: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`), for `ids == 0`.
    pub entry_rows: u32,
    /// Bytes from the id of a row to the next row's (0: 4, consecutive ids). With
    /// `SpkStepCtl::BYTES`, `ids` names one field of every entry's control block.
    pub ids_stride: u32,
    /// Added r times to the id of row r: with the entry's rows it turns `commit_row`, a row of the
    /// entry's window, into a row of the program.
    pub id_step: u32,
    pub reserved: u32,
}

/// K02 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkResidNormArgs {
    pub streams: Dev,
    pub update: Dev,
    pub out_a: Dev,
    pub out_b: Dev,
    pub plain_in: Dev,
    pub write_gain: [f32; 3],
    pub retain: [f32; 3],
    pub read_a: [f32; 3],
    pub read_b: [f32; 3],
    pub weight_a: Dev,
    pub weight_b: Dev,
    pub eps: f32,
    pub ops: u32,
    pub rows: u32,
    pub d_model: u32,
}

/// K03 / K04 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkLinearArgs {
    pub w: SpkWeight,
    pub x: Dev,
    pub y: Dev,
    pub add: Dev,
    pub ctl: Dev,
    pub wht_sign_mask: u64,
    pub clamp: f32,
    pub epilogue: u32,
    pub rows: u32,
    pub row_sel: u32,
    pub ksplit: u32,
    /// Explicit tail padding (M0). Bit 0: [`SPK_LINEAR_FP8`].
    pub reserved: u32,
}

/// [`SpkLinearArgs::reserved`], K04 only: the call asks for the FP8 tensor core (CUDA_KERNELS.md K04, "The FP8
/// path"). A lossy path: the activations are rounded to E4M3, and the output is outside K04's parity bound.
/// K04 takes it for the calls of [`SpkLinearArgs::takes_fp8`] and computes every other call as without the bit.
pub const SPK_LINEAR_FP8: u32 = 1;
/// The fewest output rows of a matrix that K04's FP8 path takes: below it rounding the activations costs
/// more time than the tensor core saves.
pub const SPK_FP8_MIN_N: u32 = 1024;
/// A row of K activations as operands of the FP8 path is K + 16 bytes: a byte a value, and the row's scale.
pub const SPK_FP8_ROW_TAIL: u32 = 16;

impl SpkLinearArgs {
    /// Whether K04 computes this call on the FP8 tensor core: it asks for it ([`SPK_LINEAR_FP8`]), it is all
    /// rows, however few, the matrix is tiled with at least [`SPK_FP8_MIN_N`] rows and K a multiple of 64,
    /// the epilogue is one the path has, and four outputs and their addends can move as 8 bytes. A function
    /// of the call alone, the same in the device's launcher (`spk_linear_fp8_takes`) and here, so that a
    /// reference computes what a device does. A decode step (K03) never takes the path.
    pub fn takes_fp8(&self) -> bool {
        let (w, tiled) = (&self.w, [TensorFormat::Int4G32T16 as u32, TensorFormat::Mxfp8T16 as u32]);
        let clamp = if self.clamp == 0.0 { 16.0 } else { self.clamp };
        self.reserved & SPK_LINEAR_FP8 != 0
            && self.row_sel == SPK_ROWS_ALL
            && tiled.contains(&w.format)
            && w.n >= SPK_FP8_MIN_N
            && w.n % 16 == 0
            && w.k > 0
            && w.k % 64 == 0
            && (self.y | self.add) & 7 == 0
            && match self.epilogue {
                SPK_EPI_NONE => true,
                SPK_EPI_ADD_BF16 => self.add != 0,
                // The activation's fast form takes a clamp that is a power of two, 0.5 to 256 (`ClampP::set`).
                SPK_EPI_CLAMPED_RELU2_BF16 => (-1..=8).any(|e| clamp == 2f32.powi(e)),
                _ => false,
            }
    }

    /// Bytes of operands the FP8 path needs for this call's rows.
    pub fn fp8_operand_bytes(rows: u64, k: u32) -> u64 {
        rows * (k as u64 + SPK_FP8_ROW_TAIL as u64)
    }
}

/// K05 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkRouterArgs {
    pub gate: SpkWeight,
    pub bias: Dev,
    pub x: Dev,
    pub logits_in: Dev,
    pub logits: Dev,
    pub ids: Dev,
    pub weights: Dev,
    pub groups: Dev,
    pub ctl: Dev,
    pub routed_scale: f32,
    pub cum_mass: f32,
    pub top_k: u32,
    pub min_k: u32,
    pub prune: u32,
    pub rows: u32,
    pub row_sel: u32,
    pub group_width: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`): whose `active_routes` a row's routes count in. The
    /// groups are over all rows.
    pub entry_rows: u32,
    pub reserved: u32,
}

/// K07 with the experts' hidden activations in a ring of fixed size (CUDA_KERNELS.md K07): the W25 experts
/// it takes, and the slots of `h` it needs, whatever the number of rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRing {
    pub n_mid: u32,
    pub k_lat: u32,
    pub slots: u32,
}

/// K06 / K07 / K08 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkExpertArgs {
    pub experts: SpkWeight,
    pub a: Dev,
    pub groups: Dev,
    pub h: Dev,
    pub y: Dev,
    pub out: Dev,
    pub latent_norm_weight: Dev,
    pub eps: f32,
    pub clamp: f32,
    pub rows: u32,
    /// The rows `h` has room for, `top_k` slots each: the hidden activations of route `s` of row `t` are in
    /// slot `t · top_k + s`. 0 stands for `rows`. With fewer rows than the call has, `h` is scratch
    /// for K07's ring ([`Backend::expert_ring`]), and what it holds afterwards says nothing; a kernel
    /// that has no ring refuses the call.
    pub chunk_rows: u32,
    pub flags: u32,
    /// M0 addition (in the former tail padding): routes per row.
    pub top_k: u32,
}

/// `SpkExpertArgs::flags`, K08 only: the rows are a prefill pass's, and are all computed as those of a long pass. K08
/// sums a step's rows in another order, and a row of a prompt must not depend on how many rows are read with it.
pub const SPK_EXPERT_PREFILL: u32 = 2;

impl SpkExpertArgs {
    /// Whether `h` has a slot for every route (see `chunk_rows`).
    pub fn h_has_every_slot(&self) -> bool {
        self.chunk_rows == 0 || self.chunk_rows >= self.rows
    }
}

/// [`SpkGdpDecodeArgs::flags`] bit 0: factor commit (lever L3, CUDA_KERNELS.md K09). A state differs from the
/// one before it by a decay and `householder` rank-one updates, so a row whose state nobody copies
/// stores those instead of the whole block: the state after row `r` of a window is stored in full
/// when `r = 0` or when its position is on the checkpoint grid ([`SpkStepCtl::stores_full`]), and
/// as the factors `k̂ | v' | e` at the start of each head's share otherwise. The conv window is
/// stored in full either way. The next step starts from the last full state among the committed
/// rows and replays the factors after it ([`SpkStepCtl::factor_chain`]), with the bits of the
/// stored state.
///
/// Needs `rows < ring_entries` and leaves two obligations to the host: a state it installs at
/// `ring_base` comes with `commit_row = 0`, and only entries stored in full may be copied out.
pub const SPK_GDP_FACTOR_COMMIT: u32 = 1;

/// K09 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGdpDecodeArgs {
    pub u: Dev,
    pub x: Dev,
    pub out: Dev,
    pub decay_beta: Dev,
    pub conv: Dev,
    pub decay_params: Dev,
    pub o_norm_weight: Dev,
    pub ctl: Dev,
    pub slot: Dev,
    pub ring_offset: u64,
    pub rows: u32,
    pub heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub householder: u32,
    pub flags: u32,
    /// M0 addition: width of `x`.
    pub d_model: u32,
    pub reserved: u32,
    /// M1 addition: f32 scratch of `heads × rows × gdp_record_floats` (CUDA only; the reference
    /// backend ignores it).
    pub records: Dev,
    /// Rows per entry (`SPK_MAX_ENTRIES`).
    pub entry_rows: u32,
    pub reserved2: u32,
}

/// K10 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGdpPrefillArgs {
    pub u: Dev,
    pub x: Dev,
    pub out: Dev,
    pub records: Dev,
    pub decay_beta: Dev,
    pub conv: Dev,
    pub decay_params: Dev,
    pub o_norm_weight: Dev,
    pub slot: Dev,
    pub ring_offset: u64,
    pub ring_in: u32,
    pub ring_out: u32,
    pub checkpoint_bitmap: Dev,
    pub checkpoint_out: Dev,
    pub start_position: u64,
    pub rows: u32,
    pub heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub householder: u32,
    /// The header's `reserved` field, used in M0 for the width of `x`.
    pub d_model: u32,
}

/// K11 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkDsaIndexArgs {
    pub qkv: Dev,
    pub x: Dev,
    pub q_idx: Dev,
    pub wk_wp: SpkWeight,
    pub q_norm: Dev,
    pub k_norm: Dev,
    pub head_w: Dev,
    pub x_ln: Dev,
    pub sel: Dev,
    pub ctl: Dev,
    pub slot: Dev,
    /// Position of row 0 (`from_ctl == 0`). M2: with `from_ctl != 0` it is an offset added to
    /// `ctl->position` (draft pass `j ≥ 1` runs at `position + j − 1`); the trunk passes 0.
    pub start_position: u64,
    pub ops: u32,
    pub rows: u32,
    pub kv_layer: u32,
    pub topk: u32,
    pub from_ctl: u32,
    pub row_sel: u32,
    /// M0 additions: the attention and indexer geometry.
    pub q_heads: u32,
    pub head_dim: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    /// M1 additions: f32 scratch `[scores_rows, scores_stride]` of the CUDA kernels — the
    /// top-k's indexer scores of the visible positions, and the append's indexer projection
    /// (`idx_dim + idx_heads` floats per row); the reference backend ignores it.
    pub scores: Dev,
    pub scores_stride: u32,
    pub scores_rows: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`).
    pub entry_rows: u32,
    /// `SPK_DSA_EXTEND`: the rows of an entry in `x`.
    pub window: u32,
}

/// K12 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkSmqaArgs {
    pub qkv: Dev,
    pub sel: Dev,
    pub out: Dev,
    pub ctl: Dev,
    pub slot: Dev,
    pub rows: u32,
    pub kv_layer: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub topk: u32,
    pub row_sel: u32,
    /// M1 addition: f32 scratch of `parts_floats` floats for the CUDA kernel's per-block partial
    /// sums; null means one block per row. [`smqa_parts_floats`] of all rows and `topk.div_ceil(32)`
    /// blocks is always enough. A call without entries makes do with less. A batch is split as one
    /// entry alone would be, and is refused if all its rows do not fit that way. The reference
    /// backend ignores it.
    pub parts: Dev,
    pub parts_floats: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`).
    pub entry_rows: u32,
}

/// Floats of `SpkSmqaArgs::parts` that let each of `rows` rows be split over `blocks` blocks:
/// per row, a (maximum, sum) pair per head and block, padded to a line, then the blocks' partial
/// sums with the head dimension padded to a line.
pub fn smqa_parts_floats(rows: u32, blocks: u32, heads: u32, head_dim: u32) -> u64 {
    let pad32 = |v: u64| v.div_ceil(32) * 32;
    rows as u64 * (pad32(2 * heads as u64 * blocks as u64) + blocks as u64 * heads as u64 * pad32(head_dim as u64))
}

/// K13 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkHeadArgs {
    pub head: SpkWeight,
    pub q2_codes: SpkWeight,
    pub q2_params: SpkWeight,
    pub shortlist: Dev,
    pub x: Dev,
    pub logits: Dev,
    pub approx: Dev,
    pub cand_ids: Dev,
    pub cand_logits: Dev,
    pub argmax_out: Dev,
    pub ctl: Dev,
    pub margin: f32,
    pub ops: u32,
    pub rows: u32,
    pub cap: u32,
    pub min_rank: u32,
    pub row_sel: u32,
    pub reserved: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`).
    pub entry_rows: u32,
    /// Bytes from a row's `argmax_out` to the next row's (0: 4). With `SpkStepCtl::BYTES` the
    /// draft head writes one field of every entry's control block.
    pub argmax_stride: u32,
    /// L1 only. If nonzero, `argmax_out` points into `window_ids[draft_index]` of the
    /// first control block, with one row per block. Independent of `ctl` for fault reporting.
    pub draft_index: u32,
}

impl SpkHeadArgs {
    /// Control block and zero-based confidence slot of a single MTP entry after splitting.
    pub fn draft_control(&self) -> Result<Option<(Dev, usize)>, BackendError> {
        if self.draft_index == 0 {
            return Ok(None);
        }
        let i = self.draft_index as usize;
        if i > 7 || self.rows != 1 || self.argmax_stride as usize != SpkStepCtl::BYTES || self.argmax_out <= SpkStepCtl::window_id_offset(i) {
            return Err(BackendError::Invalid("L1 needs one window_ids[1..7] output per control block".into()));
        }
        Ok(Some((self.argmax_out - SpkStepCtl::window_id_offset(i), i - 1)))
    }
}

/// K14 arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkSampleArgs {
    pub ctl: Dev,
    pub cand_ids: Dev,
    pub cand_logits: Dev,
    pub logits: Dev,
    pub sampled: Dev,
    pub ops: u32,
    pub rows: u32,
    pub cap: u32,
    pub vocab: u32,
    /// M0 additions: ring size for `ring_base` advance in `verify_commit`.
    pub ring_entries: u32,
    /// Rows per entry (`SPK_MAX_ENTRIES`). An entry with fewer drafts than the program's window
    /// has rows for (`k_drafts + 1 < rows`) verifies its own; the rows after them are padding,
    /// which a commit never reaches.
    pub entry_rows: u32,
}

/// K15 op: rotate the q and k heads of the window's rows (RoPE) in place and store each row's K
/// and V in the slot's KV arena.
pub const SPK_GQA_ROPE_APPEND: u32 = 1;
/// K15 op: copy whole KV rows of the window — every layer of the packed row — from `moves[i].0`
/// to `moves[i].1` (window rows, relative to row 0), in order: the accepted path of a tree.
pub const SPK_GQA_KV_MOVE: u32 = 2;
/// The parent of the root row of a draft tree (`tree[0]`).
pub const SPK_TREE_ROOT: u32 = u32::MAX;
/// The most rows of a speculation window: two activation operands of 8 rows (ADR-011).
pub const SPK_MAX_WINDOW_ROWS: u32 = 16;

/// Bytes of one position of a dense GQA KV arena: every layer's K then V, BF16, side by side.
pub const fn gqa_kv_row_bytes(layers: u32, kv_heads: u32, head_dim: u32) -> u32 {
    layers * 2 * kv_heads * head_dim * 2
}

/// K15 `gqa_kv` arguments (the dense GQA architecture; reference backend only, not in the C
/// header — [`Backend::launch_dense`]).
///
/// The KV arena of the slot is one region (`kv_rows[0]`) of `capacity_tokens` rows of
/// [`gqa_kv_row_bytes`]: layer `l`'s K at `l · 4 · kv_heads · head_dim` bytes into the row, its V
/// `2 · kv_heads · head_dim` bytes later. Window row `r` is stored at row `base + r` of the arena,
/// `base` being the position of row 0; its RoPE position is `base + depth(r)` — `base + r` in a
/// chain.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGqaKvArgs {
    /// BF16 `[rows, (q_heads + 2 · kv_heads) · head_dim]`: q heads, k heads, v heads per row.
    pub qkv: Dev,
    /// f32 `[head_dim / 2]`: the RoPE inverse frequencies.
    pub inv_freq: Dev,
    /// u32 `[rows]`: the parent row of each row of a draft tree (`tree[0] == SPK_TREE_ROOT`, every
    /// other parent an earlier row). NULL: a chain, row `r`'s parent is `r − 1`.
    pub tree: Dev,
    /// u32 `[n_moves, 2]`: `(from, to)` window rows of `SPK_GQA_KV_MOVE`.
    pub moves: Dev,
    pub ctl: Dev,
    pub slot: Dev,
    /// Position of row 0 (`from_ctl == 0`); with `from_ctl != 0`, an offset to `ctl->position`.
    pub start_position: u64,
    pub ops: u32,
    pub rows: u32,
    pub from_ctl: u32,
    /// This launch's layer, and the layers of the packed KV row.
    pub layer: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub n_moves: u32,
    pub reserved: u32,
}

/// K16 `gqa_attend` arguments: causal grouped-query attention of the window's rows over the
/// committed positions `[0, base)` and the window rows each row sees (itself and its ancestors;
/// in a chain, the rows before it). Scale `1 / sqrt(head_dim)`, softmax in f32, BF16 out; q head
/// `h` reads KV head `h / (q_heads / kv_heads)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpkGqaAttendArgs {
    /// BF16 `[rows, (q_heads + 2 · kv_heads) · head_dim]`: the rotated queries K15 left.
    pub qkv: Dev,
    /// BF16 `[rows, q_heads · head_dim]`.
    pub out: Dev,
    /// As [`SpkGqaKvArgs::tree`].
    pub tree: Dev,
    pub ctl: Dev,
    pub slot: Dev,
    pub start_position: u64,
    pub rows: u32,
    pub from_ctl: u32,
    pub layer: u32,
    pub layers: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub reserved: u32,
}

/// One call of the dense GQA kernel families, which only the reference backend has
/// ([`Backend::launch_dense`]). They are outside [`KernelCall`] so that the 14 families of the C
/// ABI, and every backend that matches on them, are untouched.
#[derive(Debug, Clone, Copy)]
pub enum DenseCall<'a> {
    GqaKv(&'a SpkGqaKvArgs),
    GqaAttend(&'a SpkGqaAttendArgs),
}

impl DenseCall<'_> {
    /// The kernel family id: K15 or K16.
    pub fn family(&self) -> &'static str {
        match self {
            DenseCall::GqaKv(_) => "K15",
            DenseCall::GqaAttend(_) => "K16",
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            DenseCall::GqaKv(_) => "gqa_kv",
            DenseCall::GqaAttend(_) => "gqa_attend",
        }
    }
}

/// `(struct name, size, [(field, offset)])` for every C struct.
pub type AbiLayout = Vec<(&'static str, usize, Vec<(&'static str, usize)>)>;

/// Expected `(size, [(field, offset)])` of every C struct; the CUDA crate checks the C side
/// against the same table.
pub fn abi_layout() -> AbiLayout {
    use std::mem::{offset_of, size_of};
    macro_rules! layout {
        ($t:ty, $name:literal, [$($f:ident),*]) => {
            ($name, size_of::<$t>(), vec![$((stringify!($f), offset_of!($t, $f))),*])
        };
    }
    vec![
        layout!(SpkDeviceInfo, "SpkDeviceInfo", [abi_version, total_mem_bytes, integrated, direct_managed_mem_access_from_host, reserved, name]),
        layout!(SpkWeight, "SpkWeight", [dev, bytes, format, n, k, group, tile_rows, stride_bytes, sub_offsets, aux]),
        layout!(
            SpkStepCtl,
            "SpkStepCtl",
            [
                request_seed,
                position,
                rows,
                k_drafts,
                window_ids,
                slot_of_row,
                temperature,
                top_p,
                min_p,
                top_k,
                sampler_mode,
                n_stop_ids,
                stop_ids,
                context_len,
                ring_base,
                flags_in,
                slot_id,
                batch_index,
                batch,
                pad0,
                draft_records,
                draft_temperature,
                draft_gen,
                n_emit,
                n_acc,
                emit_ids,
                next_drafts,
                commit_row,
                flags_out,
                prev_position,
                cand_count,
                active_routes,
                prev_ring_base,
                pad1,
                draft_confidence
            ]
        ),
        layout!(SpkSlotView, "SpkSlotView", [kv_rows, index_keys, ring, capacity_tokens, kv_layers, ring_entries, recurrent_bytes, page_table]),
        layout!(SpkBatchView, "SpkBatchView", [batch_size, graph_batch, k_drafts, flags, slot_ids, ctls, slot_table, staging, pad]),
        layout!(SpkStagingView, "SpkStagingView", [host, dev, bytes, write_seq, read_seq, record_bytes, records, pad]),
        layout!(SpkEmbedGatherArgs, "SpkEmbedGatherArgs", [ctl, ids, table, streams, plain, rows, d_model, entry_rows, ids_stride, id_step, reserved]),
        layout!(
            SpkResidNormArgs,
            "SpkResidNormArgs",
            [streams, update, out_a, out_b, plain_in, write_gain, retain, read_a, read_b, weight_a, weight_b, eps, ops, rows, d_model]
        ),
        layout!(SpkLinearArgs, "SpkLinearArgs", [w, x, y, add, ctl, wht_sign_mask, clamp, epilogue, rows, row_sel, ksplit, reserved]),
        layout!(
            SpkRouterArgs,
            "SpkRouterArgs",
            [
                gate,
                bias,
                x,
                logits_in,
                logits,
                ids,
                weights,
                groups,
                ctl,
                routed_scale,
                cum_mass,
                top_k,
                min_k,
                prune,
                rows,
                row_sel,
                group_width,
                entry_rows,
                reserved
            ]
        ),
        layout!(SpkExpertArgs, "SpkExpertArgs", [experts, a, groups, h, y, out, latent_norm_weight, eps, clamp, rows, chunk_rows, flags, top_k]),
        layout!(
            SpkGdpDecodeArgs,
            "SpkGdpDecodeArgs",
            [
                u,
                x,
                out,
                decay_beta,
                conv,
                decay_params,
                o_norm_weight,
                ctl,
                slot,
                ring_offset,
                rows,
                heads,
                key_dim,
                value_dim,
                householder,
                flags,
                d_model,
                reserved,
                records,
                entry_rows,
                reserved2
            ]
        ),
        layout!(
            SpkGdpPrefillArgs,
            "SpkGdpPrefillArgs",
            [
                u,
                x,
                out,
                records,
                decay_beta,
                conv,
                decay_params,
                o_norm_weight,
                slot,
                ring_offset,
                ring_in,
                ring_out,
                checkpoint_bitmap,
                checkpoint_out,
                start_position,
                rows,
                heads,
                key_dim,
                value_dim,
                householder,
                d_model
            ]
        ),
        layout!(
            SpkDsaIndexArgs,
            "SpkDsaIndexArgs",
            [
                qkv,
                x,
                q_idx,
                wk_wp,
                q_norm,
                k_norm,
                head_w,
                x_ln,
                sel,
                ctl,
                slot,
                start_position,
                ops,
                rows,
                kv_layer,
                topk,
                from_ctl,
                row_sel,
                q_heads,
                head_dim,
                idx_heads,
                idx_dim,
                scores,
                scores_stride,
                scores_rows,
                entry_rows,
                window
            ]
        ),
        layout!(SpkSmqaArgs, "SpkSmqaArgs", [qkv, sel, out, ctl, slot, rows, kv_layer, heads, head_dim, topk, row_sel, parts, parts_floats, entry_rows]),
        layout!(
            SpkHeadArgs,
            "SpkHeadArgs",
            [
                head,
                q2_codes,
                q2_params,
                shortlist,
                x,
                logits,
                approx,
                cand_ids,
                cand_logits,
                argmax_out,
                ctl,
                margin,
                ops,
                rows,
                cap,
                min_rank,
                row_sel,
                reserved,
                entry_rows,
                argmax_stride,
                draft_index
            ]
        ),
        layout!(SpkSampleArgs, "SpkSampleArgs", [ctl, cand_ids, cand_logits, logits, sampled, ops, rows, cap, vocab, ring_entries, entry_rows]),
    ]
}

// The documented sizes (ARCHITECTURE.md §5.3, and the derived sizes of the other structs).
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SpkStepCtl>() == 512 && align_of::<SpkStepCtl>() == 8);
    assert!(offset_of!(SpkStepCtl, window_ids) == 24 && offset_of!(SpkStepCtl, batch_index) == 196);
    assert!(offset_of!(SpkStepCtl, pad1) == 384 && offset_of!(SpkStepCtl, draft_confidence) == 484);
    assert!(offset_of!(SpkStepCtl, draft_records) == 240 && offset_of!(SpkStepCtl, draft_gen) == 252 && offset_of!(SpkStepCtl, n_emit) == 256);
    assert!(align_of::<SpkSlotView>() == 8 && offset_of!(SpkSlotView, ring) == 256 && offset_of!(SpkSlotView, page_table) == 288);
    assert!(align_of::<SpkBatchView>() == 8 && offset_of!(SpkBatchView, slot_ids) == 16);
    assert!(align_of::<SpkStagingView>() == 8 && offset_of!(SpkStagingView, write_seq) == 24);
};
const _: () = assert!(std::mem::offset_of!(SpkStepCtl, n_emit) == 256);
const _: () = assert!(std::mem::offset_of!(SpkStepCtl, context_len) == 176);
const _: () = assert!(std::mem::offset_of!(SpkStepCtl, prev_ring_base) == 380);
const _: () = assert!(std::mem::size_of::<SpkSlotView>() == 296);
const _: () = assert!(SPK_KV_PAGE_UNMAPPED == crate::state::paged::UNMAPPED);
const _: () = assert!(std::mem::offset_of!(SpkStepCtl, slot_id) == 192);
const _: () = assert!(std::mem::offset_of!(SpkStepCtl, batch) == 200);
const _: () = assert!(std::mem::size_of::<SpkBatchView>() == 256);
const _: () = assert!(std::mem::offset_of!(SpkBatchView, ctls) == 80);
const _: () = assert!(std::mem::size_of::<SpkStagingView>() == 64);
const _: () = assert!(std::mem::size_of::<SpkWeight>() == 88);
const _: () = assert!(std::mem::size_of::<SpkDeviceInfo>() == 152);

/// One launcher call (14 variants ↔ 14 kernel families ↔ 14 `spk_k_*` functions).
#[derive(Debug, Clone, Copy)]
pub enum KernelCall<'a> {
    EmbedGather(&'a SpkEmbedGatherArgs),
    ResidNorm(&'a SpkResidNormArgs),
    LinearDecode(&'a SpkLinearArgs),
    LinearPrefill(&'a SpkLinearArgs),
    RouterTopk(&'a SpkRouterArgs),
    W25Decode(&'a SpkExpertArgs),
    W25Prefill(&'a SpkExpertArgs),
    Mxfp4Moe(&'a SpkExpertArgs),
    GdpDecode(&'a SpkGdpDecodeArgs),
    GdpPrefill(&'a SpkGdpPrefillArgs),
    DsaIndex(&'a SpkDsaIndexArgs),
    SmqaAttend(&'a SpkSmqaArgs),
    HeadScreen(&'a SpkHeadArgs),
    SampleVerify(&'a SpkSampleArgs),
}

impl KernelCall<'_> {
    /// The kernel family id, K01…K14.
    pub fn family(&self) -> &'static str {
        match self {
            KernelCall::EmbedGather(_) => "K01",
            KernelCall::ResidNorm(_) => "K02",
            KernelCall::LinearDecode(_) => "K03",
            KernelCall::LinearPrefill(_) => "K04",
            KernelCall::RouterTopk(_) => "K05",
            KernelCall::W25Decode(_) => "K06",
            KernelCall::W25Prefill(_) => "K07",
            KernelCall::Mxfp4Moe(_) => "K08",
            KernelCall::GdpDecode(_) => "K09",
            KernelCall::GdpPrefill(_) => "K10",
            KernelCall::DsaIndex(_) => "K11",
            KernelCall::SmqaAttend(_) => "K12",
            KernelCall::HeadScreen(_) => "K13",
            KernelCall::SampleVerify(_) => "K14",
        }
    }

    /// The calls of one entry each that a batched call of a per-entry family (K09, K11–K14) stands
    /// for, in entry order: what such a call computes is defined as what they compute. `None` for
    /// any other call — one entry, or a family whose rows are independent of their entries (K01
    /// and K05 look up an entry's control block themselves). An error when the rows are not whole
    /// entries ([`entry_count`]).
    pub fn split_entries(&self) -> Result<Option<Vec<OwnedCall>>, BackendError> {
        // Offsets of a null pointer stay null.
        let at = |p: Dev, bytes: u64| if p == 0 { 0 } else { p + bytes };
        let ctl = |p: Dev, b: u32| at(p, b as u64 * SpkStepCtl::BYTES as u64);
        let slot = |p: Dev, b: u32| at(p, b as u64 * SpkSlotView::BYTES as u64);
        let split = |rows: u32, e: u32, f: &dyn Fn(u32, u64) -> OwnedCall| {
            if e == 0 {
                return Ok(None);
            }
            Ok(Some((0..entry_count(rows, e)?).map(|b| f(b, (b * e) as u64)).collect()))
        };
        match *self {
            KernelCall::GdpDecode(a) => split(a.rows, a.entry_rows, &|b, r| {
                let g = GdpGeom { heads: a.heads, key_dim: a.key_dim, value_dim: a.value_dim, householder: a.householder };
                OwnedCall::GdpDecode(SpkGdpDecodeArgs {
                    u: at(a.u, r * (g.conv_channels() + g.o_dim()) as u64 * 2),
                    x: at(a.x, r * a.d_model as u64 * 2),
                    out: at(a.out, r * g.o_dim() as u64 * 2),
                    ctl: ctl(a.ctl, b),
                    slot: slot(a.slot, b),
                    records: at(a.records, r * g.record_bytes()),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            KernelCall::DsaIndex(a) if a.ops & SPK_DSA_EXTEND != 0 => split(a.rows, a.entry_rows, &|b, r| {
                OwnedCall::DsaIndex(SpkDsaIndexArgs {
                    qkv: at(a.qkv, r * ((a.q_heads + 2) * a.head_dim) as u64 * 2),
                    x: at(a.x, b as u64 * (a.window * a.topk) as u64 * 4),
                    sel: at(a.sel, r * (a.topk + SPK_DSA_EXTRA) as u64 * 4),
                    ctl: ctl(a.ctl, b),
                    slot: slot(a.slot, b),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            KernelCall::DsaIndex(a) => split(a.rows, a.entry_rows, &|b, r| {
                let d = a.wk_wp.k as u64;
                OwnedCall::DsaIndex(SpkDsaIndexArgs {
                    qkv: at(a.qkv, r * ((a.q_heads + 2) * a.head_dim) as u64 * 2),
                    x: at(a.x, r * d * 2),
                    q_idx: at(a.q_idx, r * (a.idx_heads * a.idx_dim) as u64 * 2),
                    head_w: at(a.head_w, r * a.idx_heads as u64 * 4),
                    x_ln: at(a.x_ln, r * d * 2),
                    sel: at(a.sel, r * a.topk as u64 * 4),
                    ctl: ctl(a.ctl, b),
                    slot: slot(a.slot, b),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            KernelCall::SmqaAttend(a) => split(a.rows, a.entry_rows, &|b, r| {
                OwnedCall::SmqaAttend(SpkSmqaArgs {
                    qkv: at(a.qkv, r * ((a.heads + 2) * a.head_dim) as u64 * 2),
                    sel: at(a.sel, r * a.topk as u64 * 4),
                    out: at(a.out, r * (a.heads * a.head_dim) as u64 * 2),
                    ctl: ctl(a.ctl, b),
                    slot: slot(a.slot, b),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            KernelCall::HeadScreen(a) => split(a.rows, a.entry_rows, &|b, r| {
                let v = a.head.n as u64;
                let draft_screen = a.reserved == SPK_M2_HEAD_DRAFT && a.ops & SPK_HEAD_SCREEN != 0;
                let approx = if draft_screen { v + SPK_M2_SCREEN_BLOCKS as u64 } else { v };
                OwnedCall::HeadScreen(SpkHeadArgs {
                    x: at(a.x, r * a.head.k as u64 * 2),
                    logits: at(a.logits, r * v * 4),
                    approx: at(a.approx, r * approx * 4),
                    cand_ids: at(a.cand_ids, r * a.cap as u64 * 4),
                    cand_logits: at(a.cand_logits, r * a.cap as u64 * 4),
                    argmax_out: at(a.argmax_out, r * stride_or_4(a.argmax_stride)),
                    ctl: ctl(a.ctl, b),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            KernelCall::SampleVerify(a) => split(a.rows, a.entry_rows, &|b, r| {
                OwnedCall::SampleVerify(SpkSampleArgs {
                    ctl: ctl(a.ctl, b),
                    cand_ids: at(a.cand_ids, r * a.cap as u64 * 4),
                    cand_logits: at(a.cand_logits, r * a.cap as u64 * 4),
                    logits: at(a.logits, r * a.vocab as u64 * 4),
                    sampled: at(a.sampled, r * 4),
                    rows: a.entry_rows,
                    entry_rows: 0,
                    ..*a
                })
            }),
            _ => Ok(None),
        }
    }
}

/// `SpkEmbedGatherArgs::ids_stride` and `SpkHeadArgs::argmax_stride`: 0 stands for consecutive
/// 4-byte values.
pub fn stride_or_4(stride: u32) -> u64 {
    if stride == 0 {
        4
    } else {
        stride as u64
    }
}

/// The entries of a call over `rows` rows, `entry_rows` per entry (0: one entry).
pub fn entry_count(rows: u32, entry_rows: u32) -> Result<u32, BackendError> {
    match entry_rows {
        0 => Ok(1),
        e if rows > 0 && rows % e == 0 => Ok(rows / e),
        e => Err(BackendError::Invalid(format!("{rows} rows are not whole entries of {e}"))),
    }
}

/// A launcher call with its arguments by value.
#[derive(Debug, Clone, Copy)]
pub enum OwnedCall {
    EmbedGather(SpkEmbedGatherArgs),
    ResidNorm(SpkResidNormArgs),
    LinearDecode(SpkLinearArgs),
    LinearPrefill(SpkLinearArgs),
    RouterTopk(SpkRouterArgs),
    W25Decode(SpkExpertArgs),
    W25Prefill(SpkExpertArgs),
    Mxfp4Moe(SpkExpertArgs),
    GdpDecode(SpkGdpDecodeArgs),
    GdpPrefill(SpkGdpPrefillArgs),
    DsaIndex(SpkDsaIndexArgs),
    SmqaAttend(SpkSmqaArgs),
    HeadScreen(SpkHeadArgs),
    SampleVerify(SpkSampleArgs),
}

impl OwnedCall {
    pub fn of(c: &KernelCall<'_>) -> OwnedCall {
        match *c {
            KernelCall::EmbedGather(a) => OwnedCall::EmbedGather(*a),
            KernelCall::ResidNorm(a) => OwnedCall::ResidNorm(*a),
            KernelCall::LinearDecode(a) => OwnedCall::LinearDecode(*a),
            KernelCall::LinearPrefill(a) => OwnedCall::LinearPrefill(*a),
            KernelCall::RouterTopk(a) => OwnedCall::RouterTopk(*a),
            KernelCall::W25Decode(a) => OwnedCall::W25Decode(*a),
            KernelCall::W25Prefill(a) => OwnedCall::W25Prefill(*a),
            KernelCall::Mxfp4Moe(a) => OwnedCall::Mxfp4Moe(*a),
            KernelCall::GdpDecode(a) => OwnedCall::GdpDecode(*a),
            KernelCall::GdpPrefill(a) => OwnedCall::GdpPrefill(*a),
            KernelCall::DsaIndex(a) => OwnedCall::DsaIndex(*a),
            KernelCall::SmqaAttend(a) => OwnedCall::SmqaAttend(*a),
            KernelCall::HeadScreen(a) => OwnedCall::HeadScreen(*a),
            KernelCall::SampleVerify(a) => OwnedCall::SampleVerify(*a),
        }
    }

    pub fn as_call(&self) -> KernelCall<'_> {
        match self {
            OwnedCall::EmbedGather(a) => KernelCall::EmbedGather(a),
            OwnedCall::ResidNorm(a) => KernelCall::ResidNorm(a),
            OwnedCall::LinearDecode(a) => KernelCall::LinearDecode(a),
            OwnedCall::LinearPrefill(a) => KernelCall::LinearPrefill(a),
            OwnedCall::RouterTopk(a) => KernelCall::RouterTopk(a),
            OwnedCall::W25Decode(a) => KernelCall::W25Decode(a),
            OwnedCall::W25Prefill(a) => KernelCall::W25Prefill(a),
            OwnedCall::Mxfp4Moe(a) => KernelCall::Mxfp4Moe(a),
            OwnedCall::GdpDecode(a) => KernelCall::GdpDecode(a),
            OwnedCall::GdpPrefill(a) => KernelCall::GdpPrefill(a),
            OwnedCall::DsaIndex(a) => KernelCall::DsaIndex(a),
            OwnedCall::SmqaAttend(a) => KernelCall::SmqaAttend(a),
            OwnedCall::HeadScreen(a) => KernelCall::HeadScreen(a),
            OwnedCall::SampleVerify(a) => KernelCall::SampleVerify(a),
        }
    }

    /// The kernel family id, K01…K14.
    pub fn family(&self) -> &'static str {
        self.as_call().family()
    }
}

/// Memory classes of `Backend::alloc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemClass {
    State,
    Scratch,
    /// Small records both sides exchange through `Backend::read` / `Backend::write` (step control
    /// block, active-slot record, batch view). Zero-filled at allocation.
    Control,
    /// Pinned host memory with a device alias: the readback staging buffer.
    Staging,
}

/// An allocation made by a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buf {
    pub dev: Dev,
    pub bytes: u64,
    pub class: MemClass,
}

impl Buf {
    pub fn slice(&self, offset: u64, bytes: u64) -> BufSlice {
        assert!(offset + bytes <= self.bytes, "slice out of range");
        BufSlice { dev: self.dev + offset, bytes }
    }
    pub fn all(&self) -> BufSlice {
        BufSlice { dev: self.dev, bytes: self.bytes }
    }
}

/// What a backend holds as memory on demand ([`Backend::alloc_demand`]): the addresses it has reserved, and
/// how many of them have memory behind them now. All zero on a backend that has none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DemandMemoryStats {
    /// Whether [`Backend::alloc_demand`] reserves addresses and takes their memory later. Where it is `false`,
    /// such a buffer is an [`Backend::alloc`] like any other.
    pub enabled: bool,
    /// The unit in which memory comes and goes; 0 where none does.
    pub chunk_bytes: u64,
    /// Addresses reserved, in bytes. They cost no memory.
    pub reserved_bytes: u64,
    /// Bytes of them that have memory now.
    pub committed_bytes: u64,
    /// The most that had memory at once.
    pub peak_committed_bytes: u64,
    /// Chunks that were given memory, and chunks that gave it back.
    pub chunks_committed: u64,
    pub chunks_released: u64,
    /// Commits that found no memory. Each left its buffer as it was.
    pub commits_refused: u64,
}

/// A byte range of device-addressable memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufSlice {
    pub dev: Dev,
    pub bytes: u64,
}

/// A captured graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphId(pub u32);

/// A capture that is abandoned if emission returns early or unwinds.
pub struct GraphCapture<'a, B: Backend + ?Sized> {
    backend: &'a mut B,
    open: bool,
}

impl<'a, B: Backend + ?Sized> GraphCapture<'a, B> {
    pub fn begin(backend: &'a mut B) -> Result<Self, BackendError> {
        backend.begin_graph()?;
        Ok(Self { backend, open: true })
    }

    pub fn backend(&mut self) -> &mut B {
        self.backend
    }

    pub fn end(mut self) -> Result<GraphId, BackendError> {
        self.open = false;
        self.backend.end_graph()
    }
}

impl<B: Backend + ?Sized> Drop for GraphCapture<'_, B> {
    fn drop(&mut self) {
        if self.open {
            self.backend.abort_graph();
        }
    }
}

/// What the backend can do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    pub name: String,
    pub is_reference: bool,
    pub sm_count: u32,
    /// K14 can sample at temperature > 0 on the device (from the screen's candidates and from
    /// the full logits). When false the engine samples such requests on the host from the full
    /// logits.
    pub in_graph_stochastic: bool,
    /// The kernels run the MTP drafter's program (K02 `PAIR`, K11 with packed norms and a
    /// position offset from the control block): steps may verify drafts (K > 0).
    pub mtp_drafter: bool,
    /// K13 screens with the Q2 head and rescores its candidates (`SPK_HEAD_SCREEN | SPK_HEAD_RESCORE`).
    pub head_screen: bool,
    /// The most entries of a step program: `SPK_MAX_ENTRIES` on the device, `SPK_MAX_BATCH` —
    /// every slot — on the reference, which computes each row on its own; 1 on a backend whose
    /// kernels take one control block, which then runs one program per decoding slot.
    pub step_entries: u32,
}

/// The result of one streaming read of the residency probe (WEIGHT_FORMAT.md §7.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamRead {
    /// Launch to completion, wall clock.
    pub seconds: f64,
    /// XOR of the even 32-bit words (low half) and wrapping sum of the odd ones (high half).
    pub checksum: u64,
}

/// The checksum a streaming read of `bytes` must report (the CPU side of the probe).
pub fn stream_checksum(bytes: &[u8]) -> u64 {
    let (mut x, mut s) = (0u32, 0u32);
    for (i, w) in bytes.chunks_exact(4).enumerate() {
        let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        if i % 2 == 0 {
            x ^= v;
        } else {
            s = s.wrapping_add(v);
        }
    }
    x as u64 | (s as u64) << 32
}

/// Rows of one decode launch a backend is held to that does not say how many it computes exactly
/// ([`Backend::max_window_rows`]): the sampled row and three drafts.
pub const EXACT_WINDOW_ROWS: u32 = 4;

/// Who executes kernel calls: the CUDA backend or the CPU reference backend.
pub trait Backend: Send {
    fn caps(&self) -> &DeviceCaps;
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError>;
    fn free(&mut self, buf: Buf);
    /// Makes a host region addressable by kernels; returns its device address.
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError>;
    /// Enqueued, ordered device-to-device copy.
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError>;
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError>;
    fn begin_graph(&mut self) -> Result<(), BackendError>;
    /// Closes the capture even when finalisation fails.
    fn end_graph(&mut self) -> Result<GraphId, BackendError>;
    /// Leave capture mode after interrupted emission. Backends can discard partial work directly.
    fn abort_graph(&mut self) {
        let _ = self.end_graph();
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError>;
    /// Host memory of the graphs that [`Backend::end_graph`] has returned, all of which the backend keeps until it is
    /// dropped. An estimate: what the process grew by while each was captured. 0 from a backend that does not measure it.
    fn graph_host_bytes(&self) -> u64 {
        0
    }
    fn sync(&mut self) -> Result<(), BackendError>;
    /// M0 addition: host write into backend memory (control block, id buffers, state reset).
    /// Ordered after previously enqueued work.
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError>;
    /// M0 addition: host read of backend memory after `sync`.
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError>;

    /// Memory on demand: `bytes` of addresses that keep their place for as long as the buffer lives, so that a
    /// captured graph may name them, and that get their memory range by range ([`Backend::commit_range`]). Until
    /// then no kernel and no copy may touch them. A backend without such memory allocates it all, as these
    /// defaults do, and the other calls have nothing to do.
    fn alloc_demand(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        self.alloc(bytes, class)
    }
    /// Gives `[offset, offset + bytes)` of a buffer of [`Backend::alloc_demand`] its memory, as far as it has none
    /// yet. What is new reads as zeros. [`BackendError::OutOfMemory`] if the machine has none left: the buffer is
    /// then as it was before the call, and so is every other one.
    fn commit_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let _ = (buf, offset, bytes);
        Ok(())
    }
    /// Gives back the memory of `[offset, offset + bytes)`, in whole chunks: one that the range covers only in
    /// part keeps its memory, and what it holds. The addresses stay the buffer's. Waits for enqueued work first.
    fn release_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let _ = (buf, offset, bytes);
        Ok(())
    }
    /// Zeroes what `[offset, offset + bytes)` of a buffer of [`Backend::alloc_demand`] has in memory; the rest
    /// of the range comes back zeroed when it is committed. Ordered after enqueued work. A buffer that is not on
    /// demand is its owner's to write before it is read, as ever: nothing happens.
    fn zero_range(&mut self, buf: Buf, offset: u64, bytes: u64) -> Result<(), BackendError> {
        let _ = (buf, offset, bytes);
        Ok(())
    }
    /// What the backend holds on demand.
    fn demand_memory_stats(&self) -> DemandMemoryStats {
        DemandMemoryStats::default()
    }
    /// Says how many conversations name each page of a shared KV pool (ADR-017): `arrays` are the pool's, a
    /// page of each belongs to every one of `names`. A backend that checks what its kernels touch holds them
    /// to it; the others have no use for it.
    fn pages_named(&mut self, arrays: &[Buf], names: &[u32]) {
        let _ = (arrays, names);
    }

    /// Dual stream (ADR-013 §3): the launches after `fork` and `lane(true)` may run beside the
    /// ones after `lane(false)`, until `join`, after which everything waits for both. A program
    /// only forks around launches that touch disjoint memory, so issue order computes what the
    /// device computes: a backend without a second stream runs the calls in issue order, which
    /// is what these defaults do.
    fn fork(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// The lane the following launches go to: the side (`true`, inside a fork) or the origin.
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        let _ = side;
        Ok(())
    }
    /// Ends a fork: the origin waits for the side's launches, and launches return to it.
    fn join(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Whether the lanes of a fork can run at the same time here, so that a program must know that
    /// they touch disjoint memory before it forks ([`lanes::Fork::check`]). Where launches run in
    /// issue order, as on the reference, the lanes compute the same whatever they touch.
    fn lanes_overlap(&self) -> bool {
        !self.caps().is_reference
    }

    /// Device attributes (`spk_rt_probe`); `None` on a backend that is not a CUDA device.
    fn device_info(&self) -> Option<SpkDeviceInfo> {
        None
    }
    /// The host address of `bytes` of backend memory at `dev`, when the host may read and write
    /// it in place (host-visible classes on unified memory). The loader fills tier B through it.
    fn host_ptr(&self, dev: Dev, bytes: u64) -> Option<*mut u8> {
        let _ = (dev, bytes);
        None
    }
    /// Ends the adoption of a region given to [`Backend::adopt`].
    fn release(&mut self, region: HostRegion) -> Result<(), BackendError> {
        let _ = region;
        Ok(())
    }
    /// Tells the device a range of pageable host memory is read-mostly (tier A′).
    fn advise_read_mostly(&mut self, dev: Dev, bytes: u64) -> Result<(), BackendError> {
        let _ = (dev, bytes);
        Ok(())
    }
    /// The pictures the image encoder of this backend takes; `None` as long as it has none open.
    fn pictures(&self) -> Option<PictureSpec> {
        None
    }
    /// Begins the encoder's pass over `picture`, in place of any that was under way.
    fn encode_picture(&mut self, picture: &PictureInput) -> Result<(), BackendError> {
        let _ = picture;
        Err(BackendError::Unsupported("no image encoder".into()))
    }
    /// Goes on with that pass, for no longer than a prefill pass of `rows` rows takes, and waits for it. `None` if there
    /// is more to do; at the end the address of the picture's rows, `[tokens, width]` in FP32 in the order of the
    /// `[IMG]` of its run, which stay there until the next pass begins.
    fn encode_more(&mut self, rows: u32) -> Result<Option<Dev>, BackendError> {
        let _ = rows;
        Err(BackendError::Unsupported("no image encoder".into()))
    }
    /// One streaming read of `[dev, dev + bytes)` by a kernel, timed (the residency probe).
    /// `None` when the backend has no such kernel (the reference backend).
    fn stream_read(&mut self, dev: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        let _ = (dev, bytes);
        Ok(None)
    }
    /// The same kernel storing what it reads: a bulk copy of `[src, src + bytes)` — device-readable,
    /// 16-byte aligned — to backend memory at `dst`, complete on return. `None` when the backend
    /// has no such kernel; the caller then uses [`Backend::write`].
    fn stream_copy(&mut self, dst: Dev, src: Dev, bytes: u64) -> Result<Option<StreamRead>, BackendError> {
        let _ = (dst, src, bytes);
        Ok(None)
    }
    /// The most rows the window of one entry may have for the kernels to compute, for each of them,
    /// what a launch of that row alone computes. The engine keeps its windows within it, the MTP
    /// drafter's and the host's: a longer window could fail on the device, or emit other tokens than
    /// K = 0.
    ///
    /// A backend whose kernels are exact over more rows than the default says so; nothing else has
    /// to change for longer windows.
    fn max_window_rows(&self) -> u32 {
        EXACT_WINDOW_ROWS
    }
    /// The ring K07 can take a pass through whose `h` has fewer slots than the pass has routes
    /// ([`SpkExpertArgs::chunk_rows`]); `None` when it needs a slot for every route.
    fn expert_ring(&self) -> Option<ExpertRing> {
        None
    }
    /// Hands the backend the scratch of K04's FP8 path, `bytes` bytes at `scratch`, 16-byte aligned, which
    /// stay the caller's and alive while calls carry [`SPK_LINEAR_FP8`]: a call of `rows` rows over K columns
    /// uses [`SpkLinearArgs::fp8_operand_bytes`] of them. `false`, and nothing kept, when the backend has no
    /// such path: it then computes a call with the bit as one without.
    fn prefill_fp8(&mut self, scratch: Dev, bytes: u64) -> Result<bool, BackendError> {
        let _ = (scratch, bytes);
        Ok(false)
    }
    /// CRC32C of the `bytes` bytes of backend memory at `dev`, 16-byte aligned, as a kernel reads
    /// them: the loader holds its copies against the artifact's checksums. `None` when the backend
    /// has no such kernel.
    fn crc32c(&mut self, dev: Dev, bytes: u64) -> Result<Option<u32>, BackendError> {
        let _ = (dev, bytes);
        Ok(None)
    }
    /// Packs the scales of a tensor of MXFP4 experts into S2 planes (CUDA_KERNELS.md K08) at
    /// `image`, line-aligned backend memory as large as the experts' W1 scale planes
    /// (`sub_offsets[2] - sub_offsets[1]` bytes each), and reads every scale back. When the result is
    /// `usable`, K08 computes the same bits from the planes: from `image` itself, or, with `install`,
    /// from the place of the W1 scale planes, which they then overwrite. The caller says which in
    /// [`SpkWeight::aux`]: the address of the first plane.
    ///
    /// Experts to `install` in are the caller's own copy, never a mapped artifact. `None`, and
    /// nothing written, when the backend packs no such tensor.
    fn s2_pack(&mut self, experts: &SpkWeight, image: Dev, install: bool) -> Result<Option<SpkS2Stats>, BackendError> {
        let _ = (experts, image, install);
        Ok(None)
    }
    /// Stores W2 of a tensor of MXFP4 experts by column (CUDA_KERNELS.md K08), where it is: K08 then leaves out the
    /// columns that a zero of W1's output multiplies, and computes the same bits. Unless the result's `aux` is 0, and
    /// the tensor as it was, it is one only for calls whose [`SpkWeight::aux`] is that.
    /// `image`: `image_bytes` of line-aligned backend memory, room for W2 of one expert at least
    /// (`stride_bytes - sub_offsets[2]`); more go through it at once if it holds them.
    ///
    /// The experts are the caller's own copy, never a mapped artifact. `None`, and nothing written, when
    /// the backend has no such kernel for the tensor.
    fn w2_columns(&mut self, experts: &SpkWeight, image: Dev, image_bytes: u64) -> Result<Option<SpkColumnsStats>, BackendError> {
        let _ = (experts, image, image_bytes);
        Ok(None)
    }
    /// Whether [`Backend::launch_dense`] runs the dense GQA families K15 and K16.
    fn has_dense_kernels(&self) -> bool {
        false
    }
    /// One call of the dense GQA families (K15 `gqa_kv`, K16 `gqa_attend`): the attention of the
    /// dense architecture, which the CUDA backend does not have yet. Recorded into a graph like a
    /// [`Backend::launch`].
    fn launch_dense(&mut self, call: &DenseCall<'_>) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(format!("{} {} (dense GQA) on {}", call.family(), call.name(), self.caps().name)))
    }
    /// The most rows of a step program, over the windows of all its entries, that the kernels take
    /// and compute exactly. All windows of a program have as many rows, so this bounds their drafts
    /// in a program of several entries: K ≤ `max_program_rows() ÷ entries − 1`.
    ///
    /// The default is the device's ([`SPK_STEP_ROWS`]).
    fn max_program_rows(&self) -> u32 {
        SPK_STEP_ROWS
    }
    /// Whether [`Backend::launch_tree`] runs the launches of a draft tree's step.
    fn has_tree_kernels(&self) -> bool {
        false
    }
    /// One launch of a draft tree's step that is not a chain's ([`crate::tree`]). Recorded into a
    /// graph like a [`Backend::launch`].
    fn launch_tree(&mut self, call: &crate::tree::TreeCall<'_>) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(format!("{} {} (draft trees) on {}", call.family(), call.name(), self.caps().name)))
    }
    /// Whether [`Backend::launch_v3`] runs `op`: a device can gain the operations of
    /// [`crate::backend_v3`] one at a time.
    fn supports_v3(&self, op: V3Op) -> bool {
        let _ = op;
        false
    }
    /// One launch of an operation that Qwen4 MoE or Muse-Glimmer need beyond K01 to K16. Recorded into
    /// a graph like a [`Backend::launch`].
    fn launch_v3(&mut self, call: &V3Call<'_>) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(format!("{} on {}", call.op(), self.caps().name)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_ctl_serialisation_matches_repr_c_offsets() {
        let mut c = SpkStepCtl { position: 77, context_len: 99, ring_base: 3, n_emit: 2, ..Default::default() };
        c.emit_ids[1] = 1234;
        c.prev_ring_base = 9;
        let b = c.to_bytes();
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 77);
        assert_eq!(u64::from_le_bytes(b[176..184].try_into().unwrap()), 99);
        assert_eq!(u32::from_le_bytes(b[256..260].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(b[268..272].try_into().unwrap()), 1234);
        assert_eq!(u32::from_le_bytes(b[380..384].try_into().unwrap()), 9);
        let back = SpkStepCtl::from_bytes(&b);
        assert_eq!(back.to_bytes(), b);
    }

    #[test]
    fn draft_confidence_uses_only_the_tail_of_the_control_block() {
        let layout = abi_layout();
        let (_, size, fields) = layout.iter().find(|t| t.0 == "SpkStepCtl").unwrap();
        assert_eq!((*size, std::mem::align_of::<SpkStepCtl>()), (512, 8));
        assert_eq!(
            fields.iter().map(|f| f.1).collect::<Vec<_>>(),
            [
                0, 8, 16, 20, 24, 56, 88, 92, 96, 100, 104, 108, 112, 176, 184, 188, 192, 196, 200, 208, 240, 248, 252, 256, 260, 264, 296, 328, 332, 336, 344,
                376, 380, 384, 484
            ]
        );
        let mut ctl = SpkStepCtl { prev_ring_base: 9, ..Default::default() };
        let legacy = ctl.to_bytes();
        assert_eq!(legacy[384..], [0; 128]);
        assert_eq!(SpkStepCtl::from_bytes(&legacy).draft_confidence, [0.0; 7]);
        ctl.draft_confidence = std::array::from_fn(|i| (i + 1) as f32 / 7.0);
        let bytes = ctl.to_bytes();
        assert_eq!(bytes[..484], legacy[..484]);
        for (i, p) in ctl.draft_confidence.iter().enumerate() {
            assert_eq!(bytes[484 + i * 4..488 + i * 4], p.to_le_bytes());
        }
        assert_eq!(SpkStepCtl::from_bytes(&bytes).draft_confidence, ctl.draft_confidence);
    }

    #[test]
    fn step_ctl_carries_the_slot_and_batch_in_former_padding() {
        let c = SpkStepCtl { slot_id: 5, batch_index: 3, batch: 0xBEEF_0000, ..Default::default() };
        let b = c.to_bytes();
        assert_eq!(u32::from_le_bytes(b[192..196].try_into().unwrap()), 5);
        assert_eq!(u32::from_le_bytes(b[196..200].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(b[200..208].try_into().unwrap()), 0xBEEF_0000);
        assert!(b[208..256].iter().all(|&x| x == 0));
        let back = SpkStepCtl::from_bytes(&b);
        assert_eq!((back.slot_id, back.batch_index, back.batch), (5, 3, 0xBEEF_0000));
    }

    #[test]
    fn batch_view_round_trips_at_its_c_offsets() {
        let mut v = SpkBatchView { batch_size: 3, graph_batch: 4, k_drafts: 0, ctls: 0x1000, slot_table: 0x2000, staging: 0x3000, ..Default::default() };
        v.slot_ids[..3].copy_from_slice(&[2, 0, 7]);
        let b = v.to_bytes();
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 7);
        assert_eq!(u64::from_le_bytes(b[80..88].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(b[96..104].try_into().unwrap()), 0x3000);
        assert_eq!(SpkBatchView::from_bytes(&b), v);
        assert_eq!(SPK_STAGING_BYTES, 16 * 1024 * 1024);
    }

    #[test]
    fn each_draft_screen_entry_has_its_own_scratch_and_control_block() {
        for rows in [1, 8, 9, 16] {
            let head = SpkHeadArgs {
                head: SpkWeight { n: 44800, k: 3072, ..Default::default() },
                rows,
                entry_rows: 1,
                ops: SPK_HEAD_SCREEN,
                reserved: SPK_M2_HEAD_DRAFT,
                ctl: 1024,
                approx: 16384,
                argmax_out: 1344,
                argmax_stride: 512,
                ..Default::default()
            };
            let calls = KernelCall::HeadScreen(&head).split_entries().unwrap().unwrap();
            assert_eq!(calls.len(), rows as usize);
            for (i, call) in calls.iter().enumerate() {
                let OwnedCall::HeadScreen(a) = call else { panic!("expected a draft screen") };
                let i = i as u64;
                assert_eq!((a.rows, a.entry_rows), (1, 0));
                assert_eq!(a.ctl, head.ctl + 512 * i);
                assert_eq!(a.argmax_out, head.argmax_out + 512 * i);
                assert_eq!(a.approx, head.approx + 4 * (44800 + 64) * i);
            }
        }
    }

    #[test]
    fn slot_view_round_trips() {
        let mut s = SpkSlotView { ring: 0x1000, capacity_tokens: 4096, kv_layers: 9, ring_entries: 4, recurrent_bytes: 28_409_856, ..Default::default() };
        s.kv_rows[8] = 0xABCD;
        let b = s.to_bytes();
        assert_eq!(SpkSlotView::from_bytes(&b), s);
        assert_eq!(u64::from_le_bytes(b[64..72].try_into().unwrap()), 0xABCD);
        assert_eq!(u64::from_le_bytes(b[280..288].try_into().unwrap()), 28_409_856);
        // Without a table the record ends in zeros: what a flat slot is to a kernel.
        assert_eq!(b[288..296], [0; 8]);
        s.page_table = 0x7000_0000_1000;
        let b = s.to_bytes();
        assert_eq!(SpkSlotView::from_bytes(&b), s);
        assert_eq!(u64::from_le_bytes(b[288..296].try_into().unwrap()), 0x7000_0000_1000);
    }
}

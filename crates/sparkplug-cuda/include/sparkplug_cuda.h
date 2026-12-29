/* sparkplug_cuda.h — the whole C interface between sparkplug and its CUDA kernels
 * (ARCHITECTURE.md §5), including the EAGLE-3 specializations of K02 and K03/K04.
 *
 * All structs are plain old data with a fixed, little-endian layout and explicit padding. Their
 * sizes and field offsets are checked at build time against the Rust #[repr(C)] mirrors in
 * sparkplug-core::backend (build.rs generates the static assertions from abi_layout()).
 *
 * M0 additions to the ARCHITECTURE.md §5 text, each in former tail padding or as a trailing field:
 *   SPK_EPI_HALF; SpkExpertArgs.top_k; SpkGdpDecodeArgs.d_model + reserved;
 *   SpkGdpPrefillArgs.reserved is used as d_model; SpkDsaIndexArgs.q_heads/head_dim/idx_heads/idx_dim;
 *   SpkLinearArgs.reserved, SpkHeadArgs.draft_index (formerly reserved2);
 *   SpkSampleArgs.ring_entries + reserved.
 *
 * Multi-slot continuous batching (ADR-003 revised), layout-compatible with ABI 1: every existing
 * size and offset is unchanged.
 *   SpkStepCtl.slot_id / batch_index / batch are carved out of pad0 (192..208); slot_of_row[] now
 *   carries the slot of each row instead of being reserved;
 *   SpkBatchView (256 B) lists the slots of one decode step; ctl->batch == NULL is the B = 1 fast
 *   path, so every launcher that takes a SpkStepCtl* reaches slot_ids[] / batch_size through it;
 *   SPK_MEM_STAGING + SpkStagingView: the 16 MiB pinned host staging buffer for token readback;
 *   SPK_MAX_BATCH, SPK_FULL_K_ENTRIES, SPK_STEP_ROWS, SPK_STAGING_BYTES.
 *
 * Batched step programs (ADR-003, M2): one program advances B <= SPK_MAX_ENTRIES decoding slots.
 * It runs B * E rows, E per entry, entry by entry. K02-K04 and K06-K08 see only rows. K01, K05,
 * K09 and K11-K14 take `entry_rows` = E: row r is row r % E of the window of entry r / E, whose
 * control block and slot record are elements r / E of the arrays at `ctl` and `slot`; 0 means one
 * entry, every row of *ctl and *slot. A row computes the same bits in every batch.
 *   SPK_MAX_ENTRIES; SpkEmbedGatherArgs.entry_rows / ids_stride / id_step; SpkRouterArgs,
 *   SpkGdpDecodeArgs, SpkDsaIndexArgs.entry_rows (appended); SpkSmqaArgs, SpkSampleArgs.entry_rows
 *   (the former `reserved`); SpkHeadArgs.entry_rows (the former `reserved2`) / argmax_stride.
 *
 * ABI 2 (ADR-017, stage 1): SpkSlotView.page_table, a trailing field, 288 B -> 296 B; SPK_KV_PAGE_SHIFT,
 * SPK_KV_PAGE_UNMAPPED. NULL is ABI 1's meaning of every other field.
 */
#ifndef SPARKPLUG_CUDA_H
#define SPARKPLUG_CUDA_H

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define SPK_ABI_VERSION 2u

typedef int32_t SpkStatus;
enum { SPK_OK = 0, SPK_E_CUDA = 1, SPK_E_UNSUPPORTED = 2, SPK_E_OOM = 3,
       SPK_E_INVALID = 4, SPK_E_CAPTURE = 5, SPK_E_FAULT = 6 };

typedef struct SpkRt    SpkRt;      /* opaque: context, the stream and its side stream, capture state, last error */
typedef struct SpkGraph SpkGraph;   /* opaque: cudaGraph_t + cudaGraphExec_t */

typedef struct SpkDeviceInfo {
  uint32_t abi_version, cc_major, cc_minor, sm_count;
  uint64_t total_mem_bytes;
  uint32_t integrated, can_map_host_memory, unified_addressing,
           host_register_supported, host_register_read_only_supported,
           can_use_host_pointer_for_registered_mem,
           pageable_memory_access, pageable_uses_host_page_tables,
           concurrent_managed_access, direct_managed_mem_access_from_host;
  uint32_t reserved[6];         /* M0: [0] registers/SM, [1] shared memory bytes/SM, [2] shared memory
                                 * bytes/block (opt-in), [3] threads/SM, [4] L2 cache bytes, [5] 0 */
  char     name[64];
} SpkDeviceInfo;

/* A stored weight tensor: the fields of a TensorDesc a kernel needs (WEIGHT_FORMAT.md §3.3). */
typedef struct SpkWeight {
  const void* dev;                  /* device address of the tensor's first byte */
  uint64_t bytes;
  uint32_t format, n, k, group;     /* TensorFormat; logical [N, K]; group size */
  uint32_t tile_rows, reserved;
  uint64_t stride_bytes;
  uint64_t sub_offsets[4];
  uint64_t aux;                     /* by format. W25Q2: the WHT's sign mask. MXFP4_S2: byte of a record at
                                     * which its S2 region begins (ADR-013 §4.2). MXFP4: 0, or the device
                                     * address of the S2 planes of record 0 (sparkplug_s2.h), or 1 or 2:
                                     * W2 is stored by column (sparkplug_columns.h) */
} SpkWeight;

/* SpkWeight.format: the TensorFormat values of WEIGHT_FORMAT.md §3.3 (M1). */
enum { SPK_FMT_RAW_BF16 = 1, SPK_FMT_RAW_F32 = 2, SPK_FMT_RAW_U32 = 3, SPK_FMT_INT4G32_T16 = 16,
       SPK_FMT_MXFP8_T16 = 17, SPK_FMT_W25Q2 = 18, SPK_FMT_MXFP4 = 19, SPK_FMT_Q2G64_CODES = 20,
       SPK_FMT_Q2G64_PARAMS = 21, SPK_FMT_MXFP4_S2 = 22 };
enum { SPK_CTL_IN_DRAFT_CONFIDENCE = 1u << 1 };

/* SpkStepCtl.flags_out bits (M1: named here so that kernels and the engine share them). */
enum { SPK_CTL_SCREEN_OVERFLOW = 1u, SPK_CTL_STOP_HIT = 2u, SPK_CTL_NUMERIC_FAULT = 4u };

enum { SPK_REG_MAPPED = 1u, SPK_REG_READ_ONLY = 2u };
enum { SPK_MEM_STATE = 0, SPK_MEM_SCRATCH = 1, SPK_MEM_CONTROL = 2,    /* CONTROL: exchanged with the host by spk_rt_copy */
       SPK_MEM_STAGING = 3 };                                          /* pinned host + device alias */
enum { SPK_ADVISE_READ_MOSTLY = 1 };

/* Concurrency (ADR-003 revised): up to SPK_MAX_BATCH slots decode in one step. A program over at
 * most SPK_FULL_K_ENTRIES of them drafts at the requests' K, a larger one one token an entry. */
enum { SPK_MAX_BATCH = 16, SPK_FULL_K_ENTRIES = 3 };
enum { SPK_MAX_ENTRIES = 16,                            /* entries of one step program */
       SPK_STEP_ROWS = 32 };                            /* and its rows, all entries' windows of up to 8 together */
#define SPK_STAGING_BYTES 16777216ull                   /* 16 MiB pinned readback staging */

/* Runtime functions (20, ARCHITECTURE.md §5.2: the 15 as designed, the three of the dual stream, the
 * residency probe's streaming read and the CRC32C of a device copy). */
SpkStatus   spk_rt_probe(SpkDeviceInfo* out);
SpkStatus   spk_rt_create(uint32_t flags, SpkRt** out);
void        spk_rt_destroy(SpkRt* rt);
SpkStatus   spk_rt_register(SpkRt* rt, void* host, uint64_t bytes, uint32_t flags, void** dev);
SpkStatus   spk_rt_unregister(SpkRt* rt, void* host);
SpkStatus   spk_rt_alloc(SpkRt* rt, uint64_t bytes, uint32_t mem_class, void** host, void** dev);
SpkStatus   spk_rt_free(SpkRt* rt, void* dev, uint32_t mem_class);
SpkStatus   spk_rt_copy(SpkRt* rt, void* dst, const void* src, uint64_t bytes);
SpkStatus   spk_rt_advise(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t advice);
SpkStatus   spk_rt_graph_begin(SpkRt* rt);
/* A NULL out ends and discards an interrupted capture without instantiating it. */
SpkStatus   spk_rt_graph_end(SpkRt* rt, SpkGraph** out);
SpkStatus   spk_rt_graph_launch(SpkRt* rt, SpkGraph* g);
void        spk_rt_graph_destroy(SpkRt* rt, SpkGraph* g);
SpkStatus   spk_rt_sync(SpkRt* rt);
const char* spk_rt_last_error(SpkRt* rt);
/* Memory on demand, for state that is reserved for the longest request and used by the one that is there.
 *
 * spk_rt_alloc_demand reserves the device addresses of `bytes` bytes (SPK_MEM_STATE only) and no memory: the
 * addresses keep their place until spk_rt_free, so a captured graph may point into them. Memory comes and goes in
 * chunks of `*chunk_bytes` bytes. Where the device cannot do this, or `bytes` is less than a chunk, the memory is
 * allocated whole and zeroed, `*chunk_bytes` is 0, and the three calls below find nothing to do in it.
 *
 * spk_rt_commit_range gives the chunks under [offset, offset + bytes) their memory, zeroed on the stream before
 * anything launched afterwards. All of them or none: SPK_E_OOM leaves the range as it was, and every other one too.
 * A range that is all there already costs one load and may be asked for at any time; one that is not is refused
 * during a capture (SPK_E_CAPTURE) and inside a fork (SPK_E_INVALID).
 *
 * spk_rt_release_range waits for both lanes and takes the memory of the chunks that lie whole in the range; the
 * chunk a range begins or ends in keeps its memory and its bytes, but for the last chunk of a range that goes to
 * the end. spk_rt_zero_range zeroes what of a range has memory, on the stream. Neither inside a capture.
 *
 * spk_rt_vmm_probe says whether this device gives memory on demand, in which chunks, and how much of what is
 * reserved has memory now.
 *
 * SPARKPLUG_NO_VMM=1 makes every device one that cannot: all of the above allocates. */
typedef struct SpkVmmInfo {
  uint32_t supported;        /* 1: spk_rt_alloc_demand reserves; 0: it allocates */
  uint32_t slabs;            /* live reserved ranges */
  uint64_t chunk_bytes;      /* 0 if not supported */
  uint64_t reserved_bytes;   /* addresses of the live ranges, whole chunks */
  uint64_t committed_bytes;  /* of them, with memory */
} SpkVmmInfo;
SpkStatus   spk_rt_alloc_demand(SpkRt* rt, uint64_t bytes, uint32_t mem_class, void** dev, uint64_t* chunk_bytes);
SpkStatus   spk_rt_commit_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes);
SpkStatus   spk_rt_release_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes);
SpkStatus   spk_rt_zero_range(SpkRt* rt, void* dev, uint64_t offset, uint64_t bytes);
SpkStatus   spk_rt_vmm_probe(SpkRt* rt, SpkVmmInfo* out);
/* No more than `bytes` bytes of memory on demand at once, in whole chunks, over all ranges of the runtime; 0 for no
 * limit but the machine's. A commit that would pass it is refused as one that finds no memory: SPK_E_OOM, and
 * nothing changes. What has memory keeps it. */
SpkStatus   spk_rt_vmm_limit(SpkRt* rt, uint64_t bytes);
/* Dual stream (ADR-013 §3): fork the side stream off the stream, pick the lane launches go to
 * (0 the stream, 1 the side), join the side back (which also returns to lane 0). The side runs after
 * what was launched before the fork, and what is launched after the join runs after the side; between
 * the two nothing orders the lanes. SPK_E_INVALID: a fork or a graph launch inside a fork, the side lane
 * or a join outside one. SPK_E_CAPTURE: a capture that begins or ends inside a fork, or that a fork or a
 * join could not be recorded in. */
SpkStatus   spk_rt_fork(SpkRt* rt);
SpkStatus   spk_rt_lane(SpkRt* rt, uint32_t side);
SpkStatus   spk_rt_join(SpkRt* rt);
/* The scratch of K04's FP8 path (SPK_LINEAR_FP8): `bytes` bytes of device memory at `q`, aligned to 16 bytes, of
 * which a call of `rows` rows over K columns uses rows · (K + SPK_FP8_ROW_TAIL). The caller keeps it alive while
 * calls ask for the path; NULL takes it back. Not inside a fork or a capture. */
SpkStatus   spk_rt_linear_fp8(SpkRt* rt, void* q, uint64_t bytes);
/* M0 item 12 / WEIGHT_FORMAT.md §7.3: reads [dev, dev + bytes) once with a streaming kernel and
 * waits for it. `blocks` = 0 picks the default launch plan. `checksum` = XOR of the even 32-bit
 * words (low half) and the wrapping sum of the odd ones (high half); `seconds` = launch to done.
 * A non-NULL `copy_to` also receives the bytes: the loader's bulk copy from a device-readable
 * host mapping into device memory. */
SpkStatus   spk_rt_stream_read(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t blocks,
                               void* copy_to, uint64_t* checksum, double* seconds);
/* CRC32C of [dev, dev + bytes) as a kernel reads it, `dev` 16-byte aligned: what the loader holds
 * against the checksums the artifact stores (WEIGHT_FORMAT.md §7.4). Waits for the result. */
SpkStatus   spk_rt_crc32c(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t* crc);

/* The step control block and the active-slot record (§5.3). */
typedef struct SpkStepCtl {                 /* 512 bytes */
  uint64_t request_seed;        /*   0 */
  uint64_t position;            /*   8  absolute position of row 0 */
  uint32_t rows;                /*  16  M = 1 + K */
  uint32_t k_drafts;            /*  20 */
  uint32_t window_ids[8];       /*  24  [last emitted token, d1, …] */
  uint32_t slot_of_row[8];      /*  56  slot of each row (all = slot_id for one slot's 1 + K rows) */
  float    temperature;         /*  88 */
  float    top_p;               /*  92 */
  float    min_p;               /*  96 */
  uint32_t top_k;               /* 100  0 = off */
  uint32_t sampler_mode;        /* 104  0 greedy, 1 candidates */
  uint32_t n_stop_ids;          /* 108 */
  uint32_t stop_ids[16];        /* 112 */
  uint64_t context_len;         /* 176  positions with committed KV rows */
  uint32_t ring_base;           /* 184  ring entry holding the committed GDP state */
  uint32_t flags_in;            /* 188  bit 0 HEAD_AUDIT, bit 1 DRAFT_CONFIDENCE */
  uint32_t slot_id;             /* 192  the slot this block drives; never implicitly 0 */
  uint32_t batch_index;         /* 196  entry in the batch view; 0 on the B = 1 fast path */
  const struct SpkBatchView* batch; /* 200  NULL = B = 1 fast path */
  uint8_t  pad0[32];            /* 208 */
  uint64_t draft_records;       /* 240  SpkDraftGen[2] of this slot, or 0: greedy drafts, K14's plain draw */
  float    draft_temperature;   /* 248  the drafter's temperature for a sampled draft */
  uint32_t draft_gen;           /* 252  which SpkDraftGen the window's drafts are in; the draft head moves it */
  uint32_t n_emit;              /* 256  1 + n_acc, truncated at a stop token */
  uint32_t n_acc;               /* 260 */
  uint32_t emit_ids[8];         /* 264 */
  uint32_t next_drafts[8];      /* 296 */
  uint32_t commit_row;          /* 328 */
  uint32_t flags_out;           /* 332  bit 0 SCREEN_OVERFLOW, bit 1 STOP_HIT, bit 2 NUMERIC_FAULT */
  uint64_t prev_position;       /* 336 */
  uint32_t cand_count[8];       /* 344 */
  uint32_t active_routes;       /* 376 */
  uint32_t prev_ring_base;      /* 380 */
  uint8_t  pad1[100];           /* 384 */
  float    draft_confidence[7]; /* 484  L1 top probability for window_ids[1..7], zero if absent */
} SpkStepCtl;

#ifdef __cplusplus
static_assert(sizeof(SpkStepCtl) == 512 && alignof(SpkStepCtl) == 8, "step control block layout");
static_assert(offsetof(SpkStepCtl, window_ids) == 24 && offsetof(SpkStepCtl, pad1) == 384 &&
              offsetof(SpkStepCtl, draft_confidence) == 484, "draft offsets");
static_assert(offsetof(SpkStepCtl, draft_records) == 240 && offsetof(SpkStepCtl, draft_temperature) == 248 &&
              offsetof(SpkStepCtl, draft_gen) == 252 && offsetof(SpkStepCtl, n_emit) == 256, "sampled-draft fields");
#endif

/* Sampled drafts (sparkplug-core `sampled_drafts`). The draft head, asked with SPK_HEAD_DRAW, draws the
 * draft of an entry whose control block names records, and leaves here what it drew and from which
 * distribution; K14, asked with SPK_SV_COUPLED, samples the row behind such a draft by the residual rule
 * against it. A slot has two generations: draft 0 begins the one that is not current and makes it
 * current, so the one a step began with outlives the drafts that step makes. */
enum { SPK_DRAFT_SLOTS = 7,            /* drafts of a generation: window_ids[1..7] */
       SPK_DRAFT_KEEP = 512,           /* most tokens of a draft's distribution: the draft screen's cap */
       SPK_DRAFT_GEN_BYTES = 28800 };
typedef struct SpkDraft {                   /* 4104 bytes */
  uint32_t token;                           /* the draft */
  uint32_t n;                               /* tokens of its distribution; 0: the head's best token, coupled to no row */
  uint32_t ids[SPK_DRAFT_KEEP];             /* by logit descending, id ascending */
  float    weights[SPK_DRAFT_KEEP];         /* K14's weight at the drafter's temperature, in single precision */
} SpkDraft;
typedef struct SpkDraftGen {                /* SPK_DRAFT_GEN_BYTES */
  uint64_t position;                        /* ctl.position when the drafts were made: draft j is for position + 1 + j */
  uint64_t reserved;
  SpkDraft drafts[SPK_DRAFT_SLOTS];
  uint8_t  pad[SPK_DRAFT_GEN_BYTES - 16 - SPK_DRAFT_SLOTS * 4104];
} SpkDraftGen;
#ifdef __cplusplus
static_assert(sizeof(SpkDraft) == 4104 && sizeof(SpkDraftGen) == SPK_DRAFT_GEN_BYTES && offsetof(SpkDraftGen, drafts) == 16, "draft records");
#endif

/* A KV page (ADR-017 §4): 1 << SPK_KV_PAGE_SHIFT consecutive positions of a slot, in every KV layer. */
#define SPK_KV_PAGE_SHIFT 8
#define SPK_KV_PAGE_UNMAPPED 0xFFFFFFFFu   /* a page-table entry that names no page */

typedef struct SpkSlotView {
  void*    kv_rows[16];
  void*    index_keys[16];
  void*    ring;
  uint64_t capacity_tokens;
  uint32_t kv_layers, ring_entries;
  uint64_t recurrent_bytes;
  /* NULL: position p is record p of kv_rows[l] and index_keys[l]. Else entry i is the page of positions
   * [i << SPK_KV_PAGE_SHIFT, (i + 1) << SPK_KV_PAGE_SHIFT), and position p is record
   * page_table[p >> SPK_KV_PAGE_SHIFT] << SPK_KV_PAGE_SHIFT | p & 255 of both arrays, in every layer. The
   * table has an entry for every position below capacity_tokens. At a position whose entry is
   * SPK_KV_PAGE_UNMAPPED K11 stores nothing and scores -inf without reading a key, and K12 reads no row. */
  const uint32_t* page_table;
} SpkSlotView;

/* The slots of one multi-slot decode step (SPK_MEM_CONTROL, engine-lifetime address baked into the
 * per-batch-size graphs). Entry b drives slot slot_ids[b] through ctls[b]; entries in
 * [batch_size, graph_batch) are padding. */
typedef struct SpkBatchView {               /* 256 bytes */
  uint32_t batch_size;          /*   0  B, 1..SPK_MAX_BATCH */
  uint32_t graph_batch;         /*   4  B of the captured graph: 1, 2, 4, 8, 16 */
  uint32_t k_drafts;            /*   8  K of every slot this step; at most 1 when B > SPK_FULL_K_ENTRIES */
  uint32_t flags;               /*  12 */
  uint32_t slot_ids[16];        /*  16 */
  SpkStepCtl* ctls;             /*  80  SpkStepCtl[SPK_MAX_BATCH] */
  const SpkSlotView* slot_table; /* 88  SpkSlotView[slots], indexed by slot id */
  struct SpkStagingView* staging; /* 96 */
  uint8_t  pad[152];            /* 104 */
} SpkBatchView;

/* The pinned host staging buffer (SPK_MEM_STAGING, SPK_STAGING_BYTES): one record per step,
 * written by the device, consumed in order by the host. */
typedef struct SpkStagingView {             /* 64 bytes */
  void*    host;                /*   0  pinned host address */
  void*    dev;                 /*   8  device alias */
  uint64_t bytes;               /*  16 */
  uint64_t write_seq;           /*  24  device: records written */
  uint64_t read_seq;            /*  32  host: records consumed */
  uint32_t record_bytes;        /*  40 */
  uint32_t records;             /*  44 */
  uint8_t  pad[16];             /*  48 */
} SpkStagingView;

#ifdef __cplusplus
#define SPK_LAYOUT(T, bytes, field, off) static_assert(sizeof(T) == bytes && alignof(T) == 8 && offsetof(T, field) == off, #T " layout")
#else
#define SPK_LAYOUT(T, bytes, field, off) _Static_assert(sizeof(T) == bytes && _Alignof(T) == 8 && offsetof(T, field) == off, #T " layout")
#endif
SPK_LAYOUT(SpkStepCtl, 512, batch_index, 196);
SPK_LAYOUT(SpkStepCtl, 512, batch, 200);
SPK_LAYOUT(SpkSlotView, 296, ring, 256);
SPK_LAYOUT(SpkSlotView, 296, page_table, 288);
SPK_LAYOUT(SpkBatchView, 256, slot_ids, 16);
SPK_LAYOUT(SpkBatchView, 256, ctls, 80);
SPK_LAYOUT(SpkStagingView, 64, write_seq, 24);
#undef SPK_LAYOUT

/* Launcher arguments (§5.4). */
enum { SPK_ROWS_ALL = 0, SPK_ROWS_COMMIT = 1 };

typedef struct SpkEmbedGatherArgs {
  const SpkStepCtl* ctl;  const uint32_t* ids;      /* ids == NULL → ctl->window_ids */
  SpkWeight table;
  void* streams;  void* plain;
  uint32_t rows, d_model;
  uint32_t entry_rows;                                /* for ids == NULL */
  uint32_t ids_stride;                                /* bytes from one row's id to the next (0: 4) */
  uint32_t id_step;                                   /* added r times to the id of row r */
  uint32_t reserved;
} SpkEmbedGatherArgs;

/* M2: SPK_RN_PAIR goes with SPK_RN_PLAIN only. A second plain input (`update`) is normed with
 * `weight_b` and the two normed rows are stored side by side: out_a[r] = [norm_a(plain_in[r]) ‖
 * norm_b(update[r])], 2 · d_model values per row (the input of the drafter's `eagle`).
 * SPK_RN_SUM goes with SPK_RN_WRITE: the update of row r is BF16(plain_in[r] + update[r]), with
 * plain_in f32 rows, added in f32 and rounded once (what SPK_EPI_ADD_BF16 stores). */
enum { SPK_RN_WRITE = 1, SPK_RN_READ_A = 2, SPK_RN_READ_B = 4, SPK_RN_PLAIN = 8, SPK_RN_PAIR = 16, SPK_RN_SUM = 32, SPK_RN_TAP = 64 };
typedef struct SpkResidNormArgs {
  void* streams;  const void* update;  void* out_a;  void* out_b;
  const void* plain_in;
  float write_gain[3], retain[3];
  float read_a[3], read_b[3];
  const void* weight_a;  const void* weight_b;
  float eps;  uint32_t ops, rows, d_model;
} SpkResidNormArgs;

enum { SPK_EPI_NONE = 0, SPK_EPI_CLAMPED_RELU2_BF16 = 1, SPK_EPI_ADD_BF16 = 2,
       SPK_EPI_WHT64_HALF = 3, SPK_EPI_F32 = 4, SPK_EPI_HALF = 5 /* M0 */, SPK_EPI_ADD_ROUNDED_BF16 = 7 };
typedef struct SpkLinearArgs {
  SpkWeight w;  const void* x;  void* y;  const void* add;
  const SpkStepCtl* ctl;
  uint64_t wht_sign_mask;  float clamp;
  uint32_t epilogue, rows, row_sel, ksplit;
  uint32_t reserved;                                 /* M0: explicit tail padding. Bit 0: SPK_LINEAR_FP8 */
} SpkLinearArgs;
/* SpkLinearArgs.reserved, K04 only. SPK_LINEAR_FP8 asks for the FP8 tensor core (k04_fp8.cu): a LOSSY path, which
 * rounds the activations to E4M3 and is outside K04's parity bound. K04 takes it for a call of any number of
 * rows over an INT4G32_T16 or MXFP8_T16 matrix with N >= SPK_FP8_MIN_N and K a multiple of 64, epilogue NONE,
 * CLAMPED_RELU2_BF16 (a clamp that is a power of two, 0.5 to 256) or ADD_BF16, y and add aligned to 8 bytes; any
 * other call it computes as without the bit. K03 ignores the bit. The operands need spk_rt_linear_fp8 first. */
enum { SPK_LINEAR_FP8 = 1u, SPK_FP8_MIN_N = 1024u, SPK_FP8_ROW_TAIL = 16u };

typedef struct SpkRouterArgs {
  SpkWeight gate;  const void* bias;
  const void* x;  const void* logits_in;
  void* logits;  void* ids;  void* weights;  void* groups;
  SpkStepCtl* ctl;
  float routed_scale, cum_mass;  uint32_t top_k, min_k, prune, rows, row_sel, group_width;
  uint32_t entry_rows, reserved;                      /* whose active_routes a row counts in */
} SpkRouterArgs;

typedef struct SpkExpertArgs {                        /* K06, K07, K08 */
  SpkWeight experts;
  const void* a;  const void* groups;
  void* h;  void* y;  void* out;
  const void* latent_norm_weight;  float eps, clamp;
  uint32_t rows, chunk_rows, flags;                   /* flags: bit 0 skip reduce+norm. chunk_rows: h has
                                                       * chunk_rows · top_k slots; 0: one for every route */
  uint32_t top_k;                                     /* M0: routes per row */
} SpkExpertArgs;

/* SpkExpertArgs.flags bit 1, K08 only: the rows are a prefill pass's, and are all computed as those of a long
 * pass. K08 sums a step's rows in another order, and a row of a prompt must not depend on how many rows are
 * read with it. */
enum { SPK_EXPERT_PREFILL = 2u };

/* K09 and K10 on CUDA need `records`: f32 scratch of heads × rows × R floats, with
 * R = roundup(householder + 1, 4) + householder × (key_dim + value_dim) + key_dim
 * (67,968 B per row for NemoChonk-Nano). The reference backend ignores it. */
enum { SPK_GDP_FACTOR_COMMIT = 1 };                   /* SpkGdpDecodeArgs.flags bit 0, see below */
typedef struct SpkGdpDecodeArgs {
  const void* u;  const void* x;  void* out;
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t ring_offset;
  uint32_t rows, heads, key_dim, value_dim, householder, flags;
  uint32_t d_model, reserved;                         /* M0 */
  void* records;                                      /* M1: see above */
  uint32_t entry_rows, reserved2;
} SpkGdpDecodeArgs;
/* Factor commit (lever L3). The state after row r of a window goes to ring entry base + 1 + r. With
 * the flag it is stored in full when r = 0 or when its position, ctl->position + r + 1, is a
 * multiple of 64 (a checkpoint copies it); otherwise the entry holds, at the start of each head's
 * share of the recurrent block, the factors of the row's update, k̂[nh][dk] | v'[nh][dv] | e. The
 * conv window is stored in full either way. A step then starts from the last full entry among the
 * rows 0 .. ctl->commit_row the step before committed, with the factors after it replayed: the
 * operations of the original update on its operands, so the same bits. commit_row is therefore an
 * input: a host that installs a state at ring_base leaves it 0.
 *
 * Needs nh * (dk + dv) + 1 <= dv * dk, and rows and commit_row that fit the ring: rows <
 * ring_entries, commit_row <= ring_entries - 2, else the device stores nothing and raises
 * NUMERIC_FAULT (the slot record is device memory; the reference reports an error). */

typedef struct SpkGdpPrefillArgs {
  const void* u;  const void* x;  void* out;  void* records;
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkSlotView* slot;  uint64_t ring_offset;  uint32_t ring_in, ring_out;
  const uint64_t* checkpoint_bitmap;  void* checkpoint_out;
  uint64_t start_position;
  uint32_t rows, heads, key_dim, value_dim, householder;
  uint32_t d_model;                                   /* M0: the former `reserved` */
} SpkGdpPrefillArgs;

/* M2: SPK_DSA_PACKED_NORMS goes with SPK_DSA_APPEND. The two indexer norms are the rows of one
 * [2, d_model + idx_dim] tensor (the weights q ‖ k, then the biases q ‖ k): q_norm points at it,
 * k_norm at its element d_model, and each bias is d_model + idx_dim values after its weight.
 * M2: with from_ctl != 0, start_position is an offset added to ctl->position (0 in the trunk,
 * j − 1 in draft pass j). */
enum { SPK_DSA_APPEND = 1, SPK_DSA_TOPK = 2, SPK_DSA_PACKED_NORMS = 4 };
/* SPK_DSA_EXTEND is a call of its own, for a drafter's pass j >= 1 without an indexer: one row per
 * entry at ctl->position + start_position (from_ctl = 1, start_position = j − 1). It writes the KV
 * row from qkv, and into sel, i32 [entries, topk + SPK_DSA_EXTRA], what the entry's commit row
 * selected — row ctl->commit_row of its `window` rows in x, i32 [entries · window, topk] — then
 * the positions ctl->position … + j − 1, then −1. */
enum { SPK_DSA_EXTEND = 8, SPK_DSA_EXTRA = 32 };
typedef struct SpkDsaIndexArgs {
  const void* qkv;  const void* x;  const void* q_idx;
  SpkWeight wk_wp;  const void* q_norm;  const void* k_norm;
  void* head_w;  void* x_ln;  void* sel;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t start_position;
  uint32_t ops, rows, kv_layer, topk, from_ctl, row_sel;
  uint32_t q_heads, head_dim, idx_heads, idx_dim;     /* M0 */
  /* M1: f32 scratch [scores_rows, scores_stride] of the CUDA kernels. The top-k keeps indexer
   * scores here; a row that sees more than scores_stride positions cannot select. The append
   * passes the indexer projection through it, idx_dim + idx_heads floats per row, as many rows at
   * a time as it holds. The reference backend ignores it. */
  void* scores;  uint32_t scores_stride, scores_rows;
  uint32_t entry_rows, window;                        /* window: SPK_DSA_EXTEND */
} SpkDsaIndexArgs;

typedef struct SpkSmqaArgs {
  const void* qkv;  const void* sel;  void* out;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint32_t rows, kv_layer, heads, head_dim, topk, row_sel;
  /* M1: f32 scratch [parts_floats] of the CUDA kernel. With it, the selected positions of a row
   * are split over B blocks and a second launch merges their partial sums; without it one block
   * per row walks them all. n rows of B blocks take
   *   F(n, B) = n × (pad32(2·heads·B) + B·heads·pad32(head_dim)) floats.
   * F(rows, ceil(topk / 32)) is always enough, `rows` being all rows of the call. With less:
   *   - A call without entries (`entry_rows` 0) uses fewer blocks, and one below F(rows, 2).
   *   - The rows of a batch are split as those of one entry alone are, by what F(entry_rows, B)
   *     leaves room for: the split is the order of a row's sums. The records of all `rows` have to
   *     fit as well. If they do not, the call is refused with SPK_E_INVALID and writes nothing.
   *     Below F(entry_rows, 2) there is one block per row, and no refusal.
   * The reference backend ignores it. */
  void* parts;  uint32_t parts_floats, entry_rows;
} SpkSmqaArgs;

enum { SPK_HEAD_SCREEN = 1, SPK_HEAD_RESCORE = 2, SPK_HEAD_FULL = 4, SPK_HEAD_ARGMAX = 8,
       SPK_HEAD_DRAW = 16 };   /* the draft screen: a sampled draft for the entries with draft records */
typedef struct SpkHeadArgs {
  SpkWeight head;  SpkWeight q2_codes;  SpkWeight q2_params;  const uint32_t* shortlist;
  const void* x;  void* logits;  void* approx;
  uint32_t* cand_ids;  float* cand_logits;  uint32_t* argmax_out;
  SpkStepCtl* ctl;  float margin;
  uint32_t ops, rows, cap, min_rank, row_sel, reserved;
  uint32_t entry_rows;
  uint32_t argmax_stride;                             /* bytes from one row's argmax_out to the next (0: 4) */
  uint32_t draft_index;                               /* L1 only, 0 or the index in window_ids of argmax_out */
} SpkHeadArgs;

/* M2: K14 draws at a temperature in (0, 1] with min_p in [0.005, 1] (anything else it is asked to
 * draw raises NUMERIC_FAULT). A row of which min_p keeps more than SPK_SV_KEEP_MAX tokens — or
 * more than `cap`, when K14 draws from the logits (cand_ids == NULL) and cap != 0 — takes the
 * greedy token and sets SCREEN_OVERFLOW: the host samples that step. Drawing from the logits,
 * K14 clears SCREEN_OVERFLOW first; a screened head's overflow stands. */
enum { SPK_SV_SAMPLE = 1, SPK_SV_VERIFY = 2,
       SPK_SV_COUPLED = 4 };   /* with SAMPLE over candidates: the residual rule for the rows behind sampled drafts */
enum { SPK_SV_KEEP_MAX = 2048 };
typedef struct SpkSampleArgs {
  SpkStepCtl* ctl;  const uint32_t* cand_ids;  const float* cand_logits;  const void* logits;
  uint32_t* sampled;  uint32_t ops, rows, cap, vocab;
  uint32_t ring_entries;                              /* M0 */
  uint32_t entry_rows;                                /* an entry may hold fewer drafts than rows - 1 */
} SpkSampleArgs;

/* Launchers (16: one for each of the 14 kernel families, and the two of the EAGLE-3 drafter). */
SpkStatus spk_k_embed_gather  (SpkRt*, const SpkEmbedGatherArgs*);    /* K01 */
/* EAGLE-3 specializations of K02 and K03/K04. TAP writes to the selected slot
 * (out_a) at pitch 3*d_model. ADD_ROUNDED_BF16 adds fin after BF16 projection. */
SpkStatus spk_k_eagle3_tap    (SpkRt*, const SpkResidNormArgs*);
SpkStatus spk_k_eagle3_fuse   (SpkRt*, const SpkLinearArgs*);
SpkStatus spk_k_resid_norm    (SpkRt*, const SpkResidNormArgs*);      /* K02 */
SpkStatus spk_k_linear_decode (SpkRt*, const SpkLinearArgs*);         /* K03 */
SpkStatus spk_k_linear_prefill(SpkRt*, const SpkLinearArgs*);         /* K04 */
SpkStatus spk_k_router_topk   (SpkRt*, const SpkRouterArgs*);         /* K05 */
SpkStatus spk_k_w25_decode    (SpkRt*, const SpkExpertArgs*);         /* K06 */
SpkStatus spk_k_w25_prefill   (SpkRt*, const SpkExpertArgs*);         /* K07 */
SpkStatus spk_k_mxfp4_moe     (SpkRt*, const SpkExpertArgs*);         /* K08 */
SpkStatus spk_k_gdp_decode    (SpkRt*, const SpkGdpDecodeArgs*);      /* K09 */
SpkStatus spk_k_gdp_prefill   (SpkRt*, const SpkGdpPrefillArgs*);     /* K10 */
SpkStatus spk_k_dsa_index     (SpkRt*, const SpkDsaIndexArgs*);       /* K11 */
SpkStatus spk_k_smqa_attend   (SpkRt*, const SpkSmqaArgs*);           /* K12 */
SpkStatus spk_k_head_screen   (SpkRt*, const SpkHeadArgs*);           /* K13 */
SpkStatus spk_k_sample_verify (SpkRt*, const SpkSampleArgs*);         /* K14 */

#ifdef __cplusplus
}
#endif
#endif /* SPARKPLUG_CUDA_H */

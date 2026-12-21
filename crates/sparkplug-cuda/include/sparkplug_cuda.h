/* sparkplug_cuda.h — the whole C interface between sparkplug and its CUDA kernels
 * (ARCHITECTURE.md §5): 15 runtime functions + 14 launchers = 29 functions.
 *
 * All structs are plain old data with a fixed, little-endian layout and explicit padding. Their
 * sizes and field offsets are checked at build time against the Rust #[repr(C)] mirrors in
 * sparkplug-core::backend (build.rs generates the static assertions from abi_layout()).
 *
 * M0 additions to the ARCHITECTURE.md §5 text, each in former tail padding or as a trailing field:
 *   SPK_EPI_HALF; SpkExpertArgs.top_k; SpkGdpDecodeArgs.d_model + reserved;
 *   SpkGdpPrefillArgs.reserved is used as d_model; SpkDsaIndexArgs.q_heads/head_dim/idx_heads/idx_dim;
 *   SpkLinearArgs.reserved, SpkHeadArgs.reserved2 (explicit tail padding);
 *   SpkSampleArgs.ring_entries + reserved.
 *
 * Multi-slot continuous batching (ADR-003 revised), layout-compatible with ABI 1: every existing
 * size and offset is unchanged.
 *   SpkStepCtl.slot_id / batch_index / batch are carved out of pad0 (192..208); slot_of_row[] now
 *   carries the slot of each row instead of being reserved;
 *   SpkBatchView (256 B) lists the slots of one decode step; ctl->batch == NULL is the B = 1 fast
 *   path, so every launcher that takes a SpkStepCtl* reaches slot_ids[] / batch_size through it;
 *   SPK_MEM_STAGING + SpkStagingView: the 16 MiB pinned host staging buffer for token readback;
 *   SPK_MAX_BATCH, SPK_MTP_MAX_BATCH, SPK_STAGING_BYTES.
 */
#ifndef SPARKPLUG_CUDA_H
#define SPARKPLUG_CUDA_H

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define SPK_ABI_VERSION 1u

typedef int32_t SpkStatus;
enum { SPK_OK = 0, SPK_E_CUDA = 1, SPK_E_UNSUPPORTED = 2, SPK_E_OOM = 3,
       SPK_E_INVALID = 4, SPK_E_CAPTURE = 5, SPK_E_FAULT = 6 };

typedef struct SpkRt    SpkRt;      /* opaque: context, one stream, capture state, last error */
typedef struct SpkGraph SpkGraph;   /* opaque: cudaGraph_t + cudaGraphExec_t */

typedef struct SpkDeviceInfo {
  uint32_t abi_version, cc_major, cc_minor, sm_count;
  uint64_t total_mem_bytes;
  uint32_t integrated, can_map_host_memory, unified_addressing,
           host_register_supported, host_register_read_only_supported,
           can_use_host_pointer_for_registered_mem,
           pageable_memory_access, pageable_uses_host_page_tables,
           concurrent_managed_access, direct_managed_mem_access_from_host;
  uint32_t reserved[6];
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
  uint64_t aux;
} SpkWeight;

enum { SPK_REG_MAPPED = 1u, SPK_REG_READ_ONLY = 2u };
enum { SPK_MEM_STATE = 0, SPK_MEM_SCRATCH = 1, SPK_MEM_CONTROL = 2,    /* CONTROL: host- and device-visible */
       SPK_MEM_STAGING = 3 };                                          /* pinned host + device alias */
enum { SPK_ADVISE_READ_MOSTLY = 1 };

/* Concurrency (ADR-003 revised): up to SPK_MAX_BATCH slots decode in one step; MTP (K > 0) runs
 * only while B <= SPK_MTP_MAX_BATCH. Step graphs are captured per batch size B = 1, 2, 4, 8. */
enum { SPK_MAX_BATCH = 16, SPK_MTP_MAX_BATCH = 2 };
#define SPK_STAGING_BYTES 16777216ull                   /* 16 MiB pinned readback staging */

/* Runtime functions (15). */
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
SpkStatus   spk_rt_graph_end(SpkRt* rt, SpkGraph** out);
SpkStatus   spk_rt_graph_launch(SpkRt* rt, SpkGraph* g);
void        spk_rt_graph_destroy(SpkRt* rt, SpkGraph* g);
SpkStatus   spk_rt_sync(SpkRt* rt);
const char* spk_rt_last_error(SpkRt* rt);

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
  uint32_t flags_in;            /* 188  bit 0 HEAD_AUDIT */
  uint32_t slot_id;             /* 192  the slot this block drives; never implicitly 0 */
  uint32_t batch_index;         /* 196  entry in the batch view; 0 on the B = 1 fast path */
  const struct SpkBatchView* batch; /* 200  NULL = B = 1 fast path */
  uint8_t  pad0[48];            /* 208 */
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
  uint8_t  pad1[128];           /* 384 */
} SpkStepCtl;

typedef struct SpkSlotView {
  void*    kv_rows[16];
  void*    index_keys[16];
  void*    ring;
  uint64_t capacity_tokens;
  uint32_t kv_layers, ring_entries;
  uint64_t recurrent_bytes;
} SpkSlotView;

/* The slots of one multi-slot decode step (SPK_MEM_CONTROL, engine-lifetime address baked into the
 * per-batch-size graphs). Entry b drives slot slot_ids[b] through ctls[b]; entries in
 * [batch_size, graph_batch) are padding. */
typedef struct SpkBatchView {               /* 256 bytes */
  uint32_t batch_size;          /*   0  B, 1..SPK_MAX_BATCH */
  uint32_t graph_batch;         /*   4  B of the captured graph: 1, 2, 4, 8 */
  uint32_t k_drafts;            /*   8  K of every slot this step; 0 when B > SPK_MTP_MAX_BATCH */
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

/* Launcher arguments (§5.4). */
enum { SPK_ROWS_ALL = 0, SPK_ROWS_COMMIT = 1 };

typedef struct SpkEmbedGatherArgs {
  const SpkStepCtl* ctl;  const uint32_t* ids;      /* ids == NULL → ctl->window_ids */
  SpkWeight table;
  void* streams;  void* plain;
  uint32_t rows, d_model;
} SpkEmbedGatherArgs;

enum { SPK_RN_WRITE = 1, SPK_RN_READ_A = 2, SPK_RN_READ_B = 4, SPK_RN_PLAIN = 8 };
typedef struct SpkResidNormArgs {
  void* streams;  const void* update;  void* out_a;  void* out_b;
  const void* plain_in;
  float write_gain[3], retain[3];
  float read_a[3], read_b[3];
  const void* weight_a;  const void* weight_b;
  float eps;  uint32_t ops, rows, d_model;
} SpkResidNormArgs;

enum { SPK_EPI_NONE = 0, SPK_EPI_CLAMPED_RELU2_BF16 = 1, SPK_EPI_ADD_BF16 = 2,
       SPK_EPI_WHT64_HALF = 3, SPK_EPI_F32 = 4, SPK_EPI_HALF = 5 /* M0 */ };
typedef struct SpkLinearArgs {
  SpkWeight w;  const void* x;  void* y;  const void* add;
  const SpkStepCtl* ctl;
  uint64_t wht_sign_mask;  float clamp;
  uint32_t epilogue, rows, row_sel, ksplit;
  uint32_t reserved;                                 /* M0: explicit tail padding */
} SpkLinearArgs;

typedef struct SpkRouterArgs {
  SpkWeight gate;  const void* bias;
  const void* x;  const void* logits_in;
  void* logits;  void* ids;  void* weights;  void* groups;
  SpkStepCtl* ctl;
  float routed_scale, cum_mass;  uint32_t top_k, min_k, prune, rows, row_sel, group_width;
} SpkRouterArgs;

typedef struct SpkExpertArgs {                        /* K06, K07, K08 */
  SpkWeight experts;
  const void* a;  const void* groups;
  void* h;  void* y;  void* out;
  const void* latent_norm_weight;  float eps, clamp;
  uint32_t rows, chunk_rows, flags;                   /* flags: bit 0 skip reduce+norm */
  uint32_t top_k;                                     /* M0: routes per row */
} SpkExpertArgs;

typedef struct SpkGdpDecodeArgs {
  const void* u;  const void* x;  void* out;
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t ring_offset;
  uint32_t rows, heads, key_dim, value_dim, householder, flags;
  uint32_t d_model, reserved;                         /* M0 */
} SpkGdpDecodeArgs;

typedef struct SpkGdpPrefillArgs {
  const void* u;  const void* x;  void* out;  void* records;
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkSlotView* slot;  uint64_t ring_offset;  uint32_t ring_in, ring_out;
  const uint64_t* checkpoint_bitmap;  void* checkpoint_out;
  uint64_t start_position;
  uint32_t rows, heads, key_dim, value_dim, householder;
  uint32_t d_model;                                   /* M0: the former `reserved` */
} SpkGdpPrefillArgs;

enum { SPK_DSA_APPEND = 1, SPK_DSA_TOPK = 2 };
typedef struct SpkDsaIndexArgs {
  const void* qkv;  const void* x;  const void* q_idx;
  SpkWeight wk_wp;  const void* q_norm;  const void* k_norm;
  void* head_w;  void* x_ln;  void* sel;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t start_position;
  uint32_t ops, rows, kv_layer, topk, from_ctl, row_sel;
  uint32_t q_heads, head_dim, idx_heads, idx_dim;     /* M0 */
} SpkDsaIndexArgs;

typedef struct SpkSmqaArgs {
  const void* qkv;  const void* sel;  void* out;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint32_t rows, kv_layer, heads, head_dim, topk, row_sel;
} SpkSmqaArgs;

enum { SPK_HEAD_SCREEN = 1, SPK_HEAD_RESCORE = 2, SPK_HEAD_FULL = 4, SPK_HEAD_ARGMAX = 8 };
typedef struct SpkHeadArgs {
  SpkWeight head;  SpkWeight q2_codes;  SpkWeight q2_params;  const uint32_t* shortlist;
  const void* x;  void* logits;  void* approx;
  uint32_t* cand_ids;  float* cand_logits;  uint32_t* argmax_out;
  SpkStepCtl* ctl;  float margin;
  uint32_t ops, rows, cap, min_rank, row_sel, reserved;
  uint32_t reserved2;                                 /* M0: explicit tail padding */
} SpkHeadArgs;

enum { SPK_SV_SAMPLE = 1, SPK_SV_VERIFY = 2 };
typedef struct SpkSampleArgs {
  SpkStepCtl* ctl;  const uint32_t* cand_ids;  const float* cand_logits;  const void* logits;
  uint32_t* sampled;  uint32_t ops, rows, cap, vocab;
  uint32_t ring_entries, reserved;                    /* M0 */
} SpkSampleArgs;

/* Launchers (14). */
SpkStatus spk_k_embed_gather  (SpkRt*, const SpkEmbedGatherArgs*);    /* K01 */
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

# M0 implementation notes

Status of Milestone M0 ([ROADMAP.md](ROADMAP.md) §3), and every place where the code had to decide
something the documents leave open or differ from their text. Each item names the code that carries it
so a reviewer can check or revert it. Passes 1 and 2 were CPU only; pass 3 (2026-12-21) ran the GPU items
on Spark A (DGX Spark, GB10, 121 GiB unified memory, the GPU dedicated to sparkplug) and is measured in §4.
M1 work is in [M1_NOTES.md](M1_NOTES.md).

**M0 exit: G-F2 passes; G-F1 passes with CV-4 read as "INT4 equal except in exact-tie cells" (§4.3,
accepted for now by decision of 2026-12-21); G-C0 passes by its second clause (measured, and the
cold-start plan is revised in §4.2).**

## 1. Done

| Item | What | Where | Tests |
|---|---|---|---|
| 1 | Six-crate workspace; `cuda` feature opt-in and off by default; NOTICE | `Cargo.toml`, `crates/*` | G-F2: the whole suite runs without CUDA |
| 2 | `.splug` header/footer/section/tensor tables, writer, reader with the conformance rules, mmap store and in-memory store | `sparkplug-format::{header, tables, reader, memstore}` | byte-exact header tests; CV-3 corruption matrix |
| 3 | Layout planner and `convert --dry-run` | `convert::{inventory, plan}`, `sparkplug convert --dry-run` | CV-1 on the real checkpoint: 31,794,925,568 B, 666 tensors, 36 sections, payload at 37,748,736 (and 54,343,503,872 B for `mxfp4`) |
| 4 | INT4-g32 with MSE clip; 16-row tile packer | `formats::int4` | known-answer vectors transcribed in Python from the spec |
| 5 | MXFP8 (checkpoint scales and online scale); E4M3-grid check | `formats::mxfp8` | KATs; the grid check runs on the fixture's DSA weights (generated on the E4M3 grid) |
| 6 | CHW25V01 validation and import; MXFP4 expert repack | `formats::{w25, mxfp4}` | validation of the real 25 GB W25 header and bit-width tables (read-only) |
| 7 | Q2 screen builder; draft-head shortlist | `formats::{q2, raw}` | Python KATs for step/offset/codes and packing |
| 8 | TOKTAB serialisation; Tekken encode/decode | `toktab`, `tekken` | real `tekken.json`: 261,144 + 1,000 specials, round trips |
| 9 | Tiny fixture generator; `TinyFixture` architecture adapter | `sparkplug-format::fixture`, `sparkplug-models::tiny_fixture` | CV-2, CV-6 on the tiny artifact |
| 10 | Reference backend, K01–K14 | `sparkplug-core::reference` | kernel unit tests |
| 11 | Engine at K = 0: FIFO, state machine, slots, cancellation; end-to-end generation | `sparkplug-core::engine`, `sparkplug-models::hybrid` | E-1…E-8 (`sparkplug-models/tests/engine.rs`), decode ≡ prefill equivalences (`tests/generate.rs`) |
| — | C header, FFI declarations, CUDA backend wrapper; ABI checked at build time | `sparkplug-cuda` | `_Static_assert` per size/offset/constant; run-time table comparison |
| — | HTTP skeleton: `/healthz`, `/health`, `/v1/models`, `/metrics`, auth, §6.9 errors, chat validation | `sparkplug-server` | `tests/http.rs` (tower `oneshot`, real engine) |
| — | CLI: `convert` (+ `--dry-run`, `--verify`, `--inspect`), `run`, `serve`, `bench`, exit codes §1.3 | `sparkplug-cli` | `tests/cli.rs` (the built binary) |

### Pass 2

| Item | What | Where | Tests |
|---|---|---|---|
| 14 | Default-on telemetry ([ADR-007](ADRs/ADR-007-telemetry.md)): seqlock span ring, sub-ms atomic histograms, exact quantiles, mode tag, `mean_a`, MTP per position, prefix-cache outcome and exact cached tokens, state and `/proc/meminfo` gauges; Prometheus series; JSONL flight recorder | `sparkplug-core::telemetry`, `engine::step`, `sparkplug-server`, `--trace-out` | unit tests (incl. concurrent producers and a per-record overhead bound), T-1…T-5 (`sparkplug-models/tests/telemetry.rs`), `tests/http.rs`, `tests/cli.rs` |
| 15 | Multi-slot continuous batching ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised): `--max-concurrency` (default 8, 1..16), per-slot GDP rings, exclusive leases, prefix fork from busy slots, interleaved tick, `BatchPlan` (graphs 1/2/4/8, K = 2 at B ≤ 2), ABI `slot_id`/`batch_index`/`batch`, `SpkBatchView`, `SpkStagingView` | `engine::{batch, step}`, `state`, `backend`, `sparkplug_cuda.h` | B-1…B-6 (`sparkplug-models/tests/batching.rs`), state-pool unit tests, ABI asserts |
| 16 | Trio findings: `posix_fadvise(DONTNEED)` on converter reads, hashing, verify and the sealed output; prefill chunk 8,192 rows; `TCP_NODELAY` default; `bench --suite decode` (reference backend, `not judged`) | `sparkplug-format::pagecache`, `engine::prefill`, `sparkplug-server::serve`, `sparkplug-cli::bench` | `tests/artifact.rs`, `tests/http.rs`, `tests/cli.rs` |

### Pass 3 (GPU, Spark A)

| Item | What | Where | Result |
|---|---|---|---|
| 12 | Residency spike: runtime shim, streaming-read kernel, five residency tiers timed on the real artifact | `sparkplug-cuda/shim/rt.cpp`, `kernels/stream.cu`, `sparkplug-format::reader::{MmapStore::open_on, ResidencyPolicy}`, `bench --suite residency` | G-C0: §4.2 |
| 13 | Converter end to end on the real inputs, twice | `sparkplug convert … --verify`, `--inspect` | G-F1: §4.1 |
| — | CV-4 against the baseline's own quantizer code | `tools/cv4_baseline_quant.py` | partial, accepted for now: §4.3 |

## 2. Not done in M0

- **CV-4 is partial**: MXFP8 is bit-equal; INT4-g32 is bit-equal except in exact-tie cells (§4.3). The
  difference is accepted for now (decision of 2026-12-21).
- HTTP generation (`/v1/chat/completions` answers 501 `not_implemented` after validation), SSE, the full
  Tekken v15 renderer with its golden corpus (T-TOK) and output parsing (§6.5); `bench --suite prefill`,
  `cold-start`, `soak` and `--url`; `--config` TOML files (flags and `SPARKPLUG_*` environment variables work).
  All of this has been built since ([M3_SERVER_NOTES.md](M3_SERVER_NOTES.md) §1, [API_AND_CLI.md](API_AND_CLI.md) §1.1, §4).

## 3. Deviations and decisions

1. **`cuda` is opt-in.** Default builds compile no CUDA; `--features cuda` compiles `shim/` and
   `kernels/` with nvcc (since pass 3; before the kernels existed the build stopped with a clear
   message). `SPARKPLUG_CUDA_CHECK_ONLY=1` type-checks the FFI layer without invoking nvcc.
2. **ABI additions** (all in former tail padding or as trailing fields, mirrored in the header and the
   Rust structs): `SPK_EPI_HALF` (plain FP16 latent for the MXFP4 experts); `SpkExpertArgs.top_k`;
   `SpkGdpDecodeArgs.d_model`; `SpkGdpPrefillArgs.reserved` used as `d_model`; `SpkDsaIndexArgs.q_heads,
   head_dim, idx_heads, idx_dim`; `SpkSampleArgs.ring_entries`; explicit tail padding fields
   (`SpkLinearArgs.reserved`, `SpkHeadArgs.reserved2`); `Backend::write/read` and
   `BoundArch::emit_sample` on the Rust side.
3. **Dry run without a shortlist** plans the draft head with 44,800 rows (the baseline's
   `shortlist_union_fr_44800`), which is what CV-1's figure assumes; `--shortlist-rows N` overrides it.
4. **Routing inputs of a latent MoE block.** The shortcut read (`x_shortcut`, pre-mixer streams,
   `shortcut_moe_pre_norm`) feeds the router and the routed latent path (`latent_down`); the FFN read
   (post-mixer, `ffn_norm`) feeds the shared experts; their sum is the block's update. CUDA_KERNELS K05
   fixes the router input; the latent and shared inputs are an assumption to confirm against the
   baseline (`HybridArch::moe`).
5. **MTP indexer norms** are stored as one `[2, D + idim]` tensor (`MTP_IDX_NORMS`): row 0
   `q_input_norm.weight ‖ k_norm.weight`, row 1 the biases.
6. **Q2 screen**: the per-row mean is computed in FP32 (the spec does not name the precision).
7. **Online MXFP8 scale**: `ceil(log2(amax/448))` is computed exactly from the float bits rather than with
   `log2f`, clamped to [−126, 127]; zero/NaN amax gives −126.
8. **`MemStore`** copies the image into a 4 KiB-aligned buffer so tile and tensor alignment hold in memory.
9. **No `TinyFixture::new(seed)`**: the tiny model is built as a real checkpoint and converted by the real
   converter (`fixture::build_artifact`), so every test runs the production path; the architecture is
   then read from the artifact (`HybridArch::from_store`): block structure from the inventory, dimensions
   from `params.json`, one program for both architectures.
10. **Ring entries** are 4 per slot (state before a step, after it, two drafts) although K = 0 needs 2,
    to keep the geometry of ARCHITECTURE §6.
11. **Engine fixes found by the E-tests**: a request cancelled while queued now ends its stream with
    `Finished { reason: Cancelled }`; `Fifo::len()` and `Fifo::push()` no longer drop cancelled entries
    silently (they are finished with a `Done(Cancelled)` transition and event), and the `Queued`
    transition is recorded under the queue lock so the log can never show `Admitted` before `Queued`.
12. **NemoChonk-Nano on a build without `cuda`** exits with code 4 (`run`, `serve`): the reference
    backend is not a serving backend for a 31.8 GB model. `bench` exits 4 for the suites that measure the
    device and 1 for `--url` (the HTTP driver is M1). A device residency tier asked of the reference
    backend exits 4. (With `--features cuda` these run: [M1_NOTES.md](M1_NOTES.md).)
13. **`run` chat rendering** implements the single-turn subset of Tekken v15 (system, model settings,
    user); markers missing from a tokenizer (the tiny fixture has no `[MODEL_SETTINGS]`) are skipped.
    The golden corpus remains the arbiter (T-TOK).
14. **HTTP**: valid chat requests get 501 `not_implemented` (a code not in §6.9) until generation over
    HTTP exists; `/metrics` exports the counters the engine has today (build info, engine state, request
    outcomes, queue depth, token counters, sampler sites). (2026-12-23: generation is there, streamed too, and the
    series are those of [API_AND_CLI.md](API_AND_CLI.md) §6.8.)
15. **Pass 2 decisions.** (a) The ABI version stays 1: `slot_id`, `batch_index` and `batch` occupy the
    first 16 bytes of the former `pad0[64]` of `SpkStepCtl`; every size and offset is still asserted.
    (b) The default slot count follows `--max-concurrency` (8), so the default memory plan grows by four
    KV arenas and four rings (ARCHITECTURE §6). (c) On the reference backend each tick runs the decoding
    slots one after another; `BatchPlan` is computed and recorded (batch-size histogram, step spans) so
    the GPU path inherits a tested plan. (d) `GenerateRequest::ignore_eos` exists for benches only.
    (e) `sparkplug_sse_event_gap_seconds` is exported but stays empty until chat streaming lands (M1);
    `bench` measures the client-side gap already. (f) Lossy = a router more aggressive than min_k 6 /
    cum_mass 0.90, or a head screen with margin < 10 or cap < 512.
16. **Pass 3 decisions.** (a) `tests/cli.rs` asserts the exit codes of deviation 12 only in builds
    without `cuda`. (b) Residency: `auto` selects the `device` tier on a CUDA backend, and a fifth tier,
    `hybrid`, exists (§4.2, [ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md)). (c) The ABI gained a 16th runtime
    function, `spk_rt_stream_read`, and `SpkDeviceInfo.reserved[0..5]` now carry registers/SM, shared
    memory per SM and per block, threads/SM and L2 bytes. (d) The loader maps the artifact with
    `MADV_HUGEPAGE`, populates the page cache and allocates device memory side by side, and copies with
    the streaming kernel (`MmapStore::open_on`). (e) `Backend::release` unregisters adopted regions; a
    registration left behind by an earlier store made a second `cudaHostRegister` of the same range
    fail (`sparkplug-cuda/src/device.rs`).

## 4. Pass 3 measurements (Spark A, 2026-12-21)

### 4.1 Real conversion (item 13, G-F1)

Inputs, all read-only: the checkpoint under `…/hf/nemochonk-nano`, the W25 file `moe_wht64_ldlq_225.bin`
(25,367,181,120 B) and the 44,800-row shortlist `shortlist_union_fr_44800.json`. The last two live
outside the checkpoint directory; they were only read.

| | Conversion 1 (default threads) | Conversion 2 (`--threads 7`) |
|---|---|---|
| Wall time, with `--verify` | 3 min 06 s | 4 min 11 s |
| Peak RSS | 9.2 GB | 11.1 GB |
| Output | 31,794,925,568 B, 666 tensors (446 lossless), 36 sections | byte-identical (`cmp`) |
| `payload_blake3` | `552eac35dd1eb4636e226e6dc48f419737ecd30bfc490fdea6e43e75b65fd54a` | same |

- **Size and layout**: exactly the planner's 31,794,925,568 B, payload at 37,748,736 (CV-1).
- **`--verify`**: `verified: 666 tensors, 36 sections, 665 tensors re-derived from sources`. The expert
  records are re-read from the W25 file and compared byte for byte, which is CV-5 on the real inputs.
- **CV-6** on the real inputs: two conversions with different thread counts are byte-identical.
- CV-2 and CV-3 remain tiny-fixture tests. CV-4: §4.3.
- The artifact is `artifacts/nemochonk-nano.splug`; `*.splug` is git-ignored and nothing was committed.

### 4.2 Residency spike (item 12, G-C0)

**Device attributes** (`spk_rt_probe`): NVIDIA GB10, compute capability 12.1, 48 SMs, integrated,
130,594,021,376 B of memory, unified addressing; 1,536 threads, 65,536 registers and 102,400 B of shared
memory per SM (101,376 B per block opt-in); L2 25,165,824 B; `HostRegisterSupported` 1,
`HostRegisterReadOnlySupported` 0, `PageableMemoryAccess` 1, `PageableMemoryAccessUsesHostPageTables` 1,
`CanMapHostMemory` 1, `CanUseHostPointerForRegisteredMem` 1; context creation 0.29 s.

**Tiers**, 31.756 GB of payload, every tier returning the same checksum `6c8519bbe12ee1ed`.
Load = map + populate + register + allocate + copy; bandwidth = one streaming read of the whole payload
by `k_stream_read` (best of the passes). Two page-cache states matter: a file that was read in through
the loader's `MADV_HUGEPAGE` mapping sits in 2 MiB folios and is mapped with 2 MiB entries (31.70 GB of
`FilePmdMapped`); one read in or written with `read()`/`write()` sits in small folios.

| Tier | Load, small folios | Load, 2 MiB folios | Steady bandwidth | ≤ 1.2 s |
|---|---:|---:|---:|---|
| `pageable` (zero copy through host page tables) | 0.67–0.83 s (3 runs) | 0.11 s | 160–163 GB/s | yes |
| `registered` (`cudaHostRegister`) | 1.71–1.89 s (3 runs) | 0.62 s | 159–163 GB/s | only with 2 MiB folios |
| `hybrid` (trunk, head, MTP in device memory; 4.78 GB) | 0.82 s | 0.30 s | 166–169 GB/s | yes |
| `device` (`cudaMalloc` + streaming copy) | 2.31 s | 1.47 s | 232–233 GB/s | no |
| `pinned` (`cudaHostAlloc` + copy) | 10.4–10.7 s (3 runs) | 10.8 s | 223–226 GB/s | no |

The copy tiers are shown with the final loader. Two earlier runs copied with `cudaMemcpy` and took
3.06 s and 6.89 s for `device` (1.12 s and 2.11 s for `hybrid`), which is why the loader copies with the
streaming kernel.

The first streaming pass over a `pageable` mapping with small folios runs at 49–53 GB/s (the device
faults the pages in); with 2 MiB folios the first pass is already at full speed.

Further facts measured for the plan: `cudaMalloc` of 32 GiB costs 1.04–1.2 s and does not parallelise;
`cudaHostAlloc` of the same costs 9.7–10.0 s; `cudaMemcpy` from the file mapping runs at 7–18 GB/s
(18.3 GB/s when the mapping was not populated first, 7 GB/s when it was), against 0.31 s for the whole
payload, about 100 GB/s, with the streaming kernel; a device atomic on pinned memory costs about 0.4 µs; an empty launch with a sync costs
4.9 µs, and 2.0 µs each when 1,000 launches are queued before one sync.

**Decisions** ([ADR-002](ADRs/ADR-002-gb10-unified-memory-mmap-format.md), M0 update):

1. Zero-copy tiers work on the GB10 (risk R-1 does not materialise), but host memory streams at about
   162 GB/s against 233 GB/s for device memory. By the rule of ROADMAP §9 the weights go to the device
   tier and cold start pays a copy: `--residency auto` = `device` on CUDA.
2. No tier both loads in ≤ 1.2 s and streams at ≥ 200 GB/s, so the cold-start stage budget is
   **re-planned in writing**: weights 1.5 s (allocate 1.1 s, which is `cudaMalloc` and has no known
   lever, plus copy 0.3–0.4 s from 2 MiB folios) instead of 1.2 s. Measured end to end in M1: `ready in
   1.80–1.91 s` including context, state pool and tokenizer, which leaves G-C3 (< 3 s) reachable.
3. The 0.31 s copy depends on 2 MiB folios. The converter drops its output from the page cache
   (pass 2), so the first load after a conversion reads the file from disk through the huge-page
   mapping and later loads find it in 2 MiB folios. A file cached any other way (copied, `cat`) loads in
   2.3 s until its cache is dropped once. G-C3's definition ("artifact in the page cache") should
   say which state; this needs a line in WEIGHT_FORMAT §7 when the gate is run.
4. `hybrid` is kept as the fast-start option (0.30 s) for when 30% less bandwidth on experts and
   embedding is acceptable; it is not the default.

### 4.3 CV-4 against the baseline's quantizer code

`tools/cv4_baseline_quant.py` loads the baseline's own quantizer functions from its source tree
(read-only, never imported as a package, no bytecode written), runs them on the checkpoint's tensors on
the CPU and compares every code, scale and zero point with the artifact.

| Format | Tensors | Result |
|---|---:|---|
| MXFP8 | 85 | **0 mismatches** |
| INT4-g32 | 133 | 93 identical; 40 differ in 302 of 3,956,539,392 codes, 73 of 123,641,856 scales, 3 zero points |

All 73 differing cells are exact ties: two MSE-clip shrink factors give the same error to the last bit
in exact arithmetic, and the winner depends on the order of an FP32 sum (torch on the CPU adds in 8 SIMD
lanes, the converter in index order). With the tool's `--sum-in-order` every one of the 133 tensors
matches bit for bit. At most 2,336 dequantized weights differ, each by the difference between two
equally good clips. Not verified: which order the baseline's GPU path uses, since CV-4 was run on the
CPU; baseline dumps from the GPU would settle it.

**Decision (maintainer, 2026-12-21): accept the INT4 tie-cell difference for now.** CV-4 for INT4 is read
as "equal except in exact-tie cells"; the converter is not changed and keeps its index-order sum. The
alternative, dumping the tensors from the running baseline and making the converter follow its
summation order, stays open: it becomes possible when baseline dumps from the GPU exist (they would say
which order the baseline's GPU path uses), and it is worth doing only if P-10 shows a difference that
these cells explain.

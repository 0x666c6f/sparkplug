# M0 implementation notes

Status of Milestone M0 ([ROADMAP.md](ROADMAP.md) §3) as implemented on the CPU, and every place where the
code had to decide something the documents leave open or differ from their text. Each item names the
code that carries it so a reviewer can check or revert it.

## 1. Done (CPU only)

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

## 2. Not done in M0 (needs the GPU or the real 31.8 GB conversion)

- **Item 12, residency spike (G-C0).** Needs CUDA on the GB10; not run. `sparkplug-cuda` provides the
  header and the Rust side of the runtime functions; the shim and the streaming-read kernel are M1/M2 work.
- **Item 13, real conversion (G-F1 on the real inputs).** The converter is complete and passes CV-2/CV-3/
  CV-6 on the tiny fixture and CV-1 on the real inputs (dry run), but writing the real 31.8 GB artifact
  was deliberately not done.
- **CV-4** (bit equality of INT4-g32 and MXFP8 against tensors quantized by the baseline's own code)
  still needs baseline dumps; the quantizers are tested against independent Python transcriptions.
- HTTP generation (`/v1/chat/completions` answers 501 `not_implemented` after validation), SSE, the full
  Tekken v15 renderer with its golden corpus (T-TOK) and output parsing (§6.5); `bench` suites;
  `--config` TOML files (flags and `SPARKPLUG_*` environment variables work).

## 3. Deviations and decisions

1. **`cuda` is opt-in.** Default builds compile no CUDA; with `--features cuda` the build stops with a
   clear message until the M1 kernels exist. `SPARKPLUG_CUDA_CHECK_ONLY=1` type-checks the FFI layer
   without invoking nvcc.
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
12. **NemoChonk-Nano on this build** exits with code 4 (`run`, `serve`): the reference backend is not a
    serving backend for a 31.8 GB model and the CUDA engine path is M1. `bench` exits 4 for local suites
    and 1 for `--url` (the HTTP driver is M1). Non-`auto`/`host` residency tiers exit 4.
13. **`run` chat rendering** implements the single-turn subset of Tekken v15 (system, model settings,
    user); markers missing from a tokenizer (the tiny fixture has no `[MODEL_SETTINGS]`) are skipped.
    The golden corpus remains the arbiter (T-TOK).
14. **HTTP**: valid chat requests get 501 `not_implemented` (a code not in §6.9) until generation over
    HTTP exists; `/metrics` exports the counters the engine has today (build info, engine state, request
    outcomes, queue depth, token counters, sampler sites).
15. **Pass 2 decisions.** (a) The ABI version stays 1: `slot_id`, `batch_index` and `batch` occupy the
    first 16 bytes of the former `pad0[64]` of `SpkStepCtl`; every size and offset is still asserted.
    (b) The default slot count follows `--max-concurrency` (8), so the default memory plan grows by four
    KV arenas and four rings (ARCHITECTURE §6). (c) On the reference backend each tick runs the decoding
    slots one after another; `BatchPlan` is computed and recorded (batch-size histogram, step spans) so
    the GPU path inherits a tested plan. (d) `GenerateRequest::ignore_eos` exists for benches only.
    (e) `sparkplug_sse_event_gap_seconds` is exported but stays empty until chat streaming lands (M1);
    `bench` measures the client-side gap already. (f) Lossy = a router more aggressive than min_k 6 /
    cum_mass 0.90, or a head screen with margin < 10 or cap < 512.

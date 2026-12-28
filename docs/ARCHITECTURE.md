# sparkplug — Architecture

Status: as built on `main` at `359a852`; what is specified and not built is marked where it stands. Date: 2026-12-23.
Vocabulary: [GLOSSARY.md](GLOSSARY.md). Artifact: [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md). Kernels:
[CUDA_KERNELS.md](CUDA_KERNELS.md). Requirements and gates: [SPEC.md](SPEC.md). Source tags are defined
in [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §0.

---

## 1. Shape of the system

```
                    ┌──────────────────────────────────────────────────────────────┐
  HTTP clients ───► │ sparkplug-server   OpenAI schema · chat template · parsers   │
  terminal    ───►  │ sparkplug-cli      serve · run · bench · convert · doctor    │
                    └───────────────┬──────────────────────────────────────────────┘
                                    │  Engine::submit(GenerateRequest) → Generation        ◄── seam S1
                    ┌───────────────▼──────────────────────────────────────────────┐
                    │ sparkplug-core     Engine · slots · batch tick · telemetry   │
                    │                    traits: ModelArch WeightStore StatePool   │
                    │                            Sampler Backend Tokenizer         │
                    │                    reference backend (CPU oracle)            │
                    └───┬─────────────────┬──────────────────────┬─────────────────┘
        ModelArch       │     WeightStore │              Backend │                         ◄── seam S2
   ┌────────────────────▼───┐  ┌──────────▼───────────┐  ┌───────▼───────────────────┐
   │ sparkplug-models       │  │ sparkplug-format     │  │ sparkplug-cuda            │
   │ HybridArch · DenseArch │  │ .splug reader/writer │  │ build.rs · kernels/*.cu   │
   │ Qwen4Arch              │  │ converter · Tekken   │  │ extern "C" · CudaBackend  │
   └────────────────────────┘  └──────────┬───────────┘  └───────────────────────────┘
                                          │  .splug file                                   ◄── seam S3
```

**Dependency rule.** Arrows point down. `sparkplug-core` depends on no other sparkplug crate and on no
CUDA symbol; everything above the FFI compiles and tests on a machine without a GPU. Only
`sparkplug-cuda` calls CUDA and contains `.cu` files.

**Three seams** (each has two adapters, so each is a real seam, not a hypothetical one):

| Seam | Interface | Production adapter | Second adapter |
|---|---|---|---|
| S1 | `Engine` (token prompt in, token events out) | the engine on the CUDA backend | the same engine on the reference backend with the tiny fixture |
| S2 | `Backend` (14 launcher calls + runtime calls, and optional ones: §3.6) | `CudaBackend` | `ReferenceBackend` |
| S3 | the `.splug` format behind `WeightStore` | `MmapStore` | `MemStore` |

Further trait seams, with two adapters or more each: `ModelArch` (`HybridArch`, `DenseArch`,
`Qwen4Arch`), `StatePool` (`HostStatePool`, `SsdStatePool`), `Sampler` (`GraphSampler`, `HostSampler`),
`Tokenizer` (`Tekken`, `ByteTokenizer`).

---

## 2. Workspace and crates

```
sparkplug/
├── Cargo.toml                       # workspace, edition 2021, resolver 2
├── LICENSE  NOTICE                  # Apache-2.0, and what comes from other projects
├── README.md
├── docs/
├── deploy/                          # systemd/ observability/ soak/
├── sdk/                             # openapi.json python/
├── tests/                           # Python tests of deploy/; golden/, what prompts and tokens are held to
├── tools/                           # ckpt_inventory.py, byte_budget.py, kernel_lab/, step_sim/ (CPU-only, stdlib-only),
│                                    # prod_bench/, sparkplug-eval/, ci/; tok_golden.py, ptxas_spill_audit.py,
│                                    # dead_units.py, cv4_baseline_quant.py, roofline_200tps.py, p4_p5_proto/,
│                                    # eagle3_hass_train/
└── crates/
    ├── sparkplug-core/
    │   └── src/
    │       ├── lib.rs  ids.rs  error.rs
    │       ├── arch.rs              # ModelArch, ArchSpec, StateGeometry, StepShape   geometry.rs  # sizes of state records
    │       ├── profile.rs           # RuntimeProfile (ADR-011)        cpu_affinity.rs  # the cores of the engine thread
    │       ├── weights.rs           # WeightStore, TensorView, roles, formats
    │       ├── layouts/             # decoders of the packed formats              numerics.rs  # scalar number formats
    │       ├── state.rs             # StatePool, SlotLease, HostStatePool, checkpoint policy
    │       ├── state/               # arena.rs shared.rs (one pool of pages) tree.rs (the prefix tree) tier.rs (the RAM tier)
    │       ├── sampler.rs           # Sampler, SamplingParams, HostSampler, GraphSampler
    │       ├── constraint.rs        # Constraint: what structured output may say (ADR-015)
    │       ├── picture.rs           # pictures in a prompt, and what the prefix cache knows them by
    │       ├── panics.rs            # a library that panics over a client's file
    │       ├── speculation.rs       # windows of drafts                           tree.rs  # draft trees
    │       ├── backend.rs           # Backend, KernelCall, Spk*Args (#[repr(C)]), SpkStepCtl
    │       ├── backend/lanes.rs     # whether the lanes of a fork may overlap     backend_v3/  # Qwen4 MoE, Muse-Glimmer
    │       ├── tokenizer.rs         # Tokenizer, ByteTokenizer                    chat.rs  # prompts without tools
    │       ├── engine/              # mod.rs fifo.rs admit.rs request.rs prefix.rs prefill.rs batch.rs k.rs costs.rs
    │       │                        # draft.rs window.rs constraint.rs dictation.rs step.rs host.rs workers.rs fault.rs metrics.rs pictures.rs
    │       │                        # picture_cache.rs
    │       ├── telemetry/           # the span ring, histograms, the JSONL sink
    │       ├── reference/           # ReferenceBackend: k01.rs … k16.rs tree.rs v3/ guard.rs
    │       └── testing.rs           # adapters that watch or disturb a real one
    ├── sparkplug-diag/
    │   └── src/                     # lib.rs tar.rs gzip.rs redact.rs shelf.rs spans.rs host.rs panics.rs
    │                                # read.rs examine.rs report.rs
    ├── sparkplug-format/
    │   └── src/
    │       ├── lib.rs  header.rs  tables.rs  checksum.rs  contents.rs  finite.rs  pagecache.rs
    │       ├── formats/             # raw.rs int4.rs mxfp8.rs w25.rs mxfp4.rs fp8.rs nvfp4.rs packed_int4.rs q2.rs
    │       ├── reader.rs            # MmapStore (residency tiers)     memstore.rs  # MemStore
    │       ├── tekken.rs  toktab.rs # the tokenizer over META_TOKTAB  tokenizer_json.rs  # Hugging Face's file
    │       ├── chat/                # muse.rs qwen4.rs: the prompts of the models without Mistral's format
    │       ├── image.rs  fixture.rs # small artifacts for tests; the tiny fixture
    │       └── convert/             # safetensors.rs keys.rs inventory.rs plan.rs staged.rs write.rs verify.rs inspect.rs
    │                                # tokenizer.rs rope.rs; by family: dense.rs muse.rs muse_packed.rs dflash.rs qwen4/
    ├── sparkplug-cuda-abi/
    │   ├── build.rs                 # C assertions against the Rust layouts and constants (§5)
    │   └── src/lib.rs               # the C compiler's layout table for the ABI tests
    ├── sparkplug-cuda/
    │   ├── build.rs                 # nvcc -arch=sm_121a -O3 -std=c++17 → libsparkplug_kernels.a
    │   ├── include/                 # the whole C interface (§5): sparkplug_cuda.h, sparkplug_m2.h (the step graph),
    │   │                            # sparkplug_s2.h (packed scales), sparkplug_columns.h (W2 by column),
    │   │                            # sparkplug_vision.h (the image encoder)
    │   ├── shim/rt.cpp              # memory, registration, copies, graph capture; a kernel file only launches
    │   ├── kernels/                 # one .cu file or more for a kernel family (Kxx of CUDA_KERNELS.md); what they share
    │   │   │                        # is in .cuh files
    │   │   ├── k01_embed.cu         k02_resid_norm.cu
    │   │   ├── k03_linear.cu        k03_batch.cu        # K03, K04
    │   │   ├── k04_fp8.cu           fp8.cuh             # K04 with --prefill-fp8
    │   │   ├── k05_router.cu
    │   │   ├── k06_experts.cu       k06_batch.cu        # K06, K07, K08
    │   │   ├── k07_ring.cu          k08_s2.cu           # --expert-ring; --packed-scales and format 22
    │   │   ├── k08_prefill.cu                           # K08 for the rows of a prefill pass
    │   │   ├── k08_batch.cu                             # W1 of K08 for the rows of a step
    │   │   ├── k08_columns.cu                           # W2 of the trunk's MXFP4 experts by column
    │   │   ├── k09_decode.cu        k10_prefill.cu
    │   │   ├── k11_dsa.cu                               # K11, K12
    │   │   ├── k13_head.cu          k13_screen.cu
    │   │   ├── k14_sample.cu        step_graph_ffi.cu   # sampling; the step graph's own kernels
    │   │   ├── l1_draft_screen.cu   l2_sparse_w2.cu     l4_fused.cu   # levers of ROADMAP.md §5
    │   │   ├── eagle3.cu                                # the EAGLE-3 drafter's forms of K02 and K03 (ADR-013 §2)
    │   │   ├── vision.cu                                # the image encoder (P6_VISION_GPU.md), for --vision
    │   │   └── stream.cu                                # the residency probe, the loader's bulk copy, CRC32C
    │   └── src/                     # lib.rs ffi.rs abi.rs device.rs step_graph/ levers/ shadow.rs vision.rs
    ├── sparkplug-models/
    │   └── src/
    │       ├── lib.rs               # model_from_store: the program that an artifact's architecture names
    │       ├── hybrid.rs            # HybridArch: NemoChonk-Nano, the tiny fixture
    │       ├── dense.rs  dense/     # DenseArch: dense GQA models, Muse-Glimmer    dflash.rs  # its drafter
    │       ├── qwen4/               # Qwen4Arch: Qwen4 MoE
    │       └── rope.rs              # the rotation of an artifact's parameters
    ├── sparkplug-server/
    │   └── src/                     # lib.rs schema.rs template/ prompt.rs parser.rs response_format.rs stop.rs json.rs
    │                                # chat.rs completions.rs responses.rs tokenize.rs openapi.rs selfcheck.rs metrics.rs
    │                                # conn.rs aside.rs places.rs guard.rs inbox.rs outbox.rs errors.rs panics.rs pictures.rs
    ├── sparkplug-otlp/
    │   └── src/                     # lib.rs trace.rs http.rs endpoint.rs headers.rs
    ├── sparkplug-cli/
    │   └── src/                     # main.rs cli/ config.rs serve.rs run.rs interactive.rs convert.rs export_taps.rs
    │                                # doctor.rs bench/ residency.rs model.rs wire/ memory.rs startup.rs selfcheck.rs vision.rs …
    └── …                            # the other crates: the table in README.md, "Workspace Architecture"
```

| Crate | Interface (what callers must know) | Hides |
|---|---|---|
| `sparkplug-core` | `Engine::open/submit/stats/health/shutdown`; the six traits; `KernelCall` | FIFO admission, slot table and batch planning, request state machine, prefill planning, step loop, MTP bookkeeping, prefix-cache policy, checkpoint retention, telemetry (ADR-007); the CPU oracle |
| `sparkplug-diag` | `write(parts, meta, redactor, out)`; `Shelf::put`; `count_panics`; `read`, `examine`, `Report` | the bundle of a server that somebody has to understand: tar and gzip without a compressor, what is private and goes, the newest five on disk, the limits for a file from elsewhere, the rules over its trace and snapshot |
| `sparkplug-format` | `MmapStore::open(path, ResidencyPolicy)`; `convert(&ConvertOptions)`; `Tekken::from_store` | every byte offset, alignment, checksum, quantizer, tile packing, residency tiering, `madvise`/`mmap` calls |
| `sparkplug-cuda` | `CudaBackend::new()` | the C interface and its `unsafe` calls, all CUDA API use, graph handles, registration bookkeeping, the build of `.cu` files |
| `sparkplug-models` | `model_from_store(&dyn WeightStore, &RouterConfig)` | the block program: which kernel family runs with which tensors, scratch buffers and epilogues, in what order |
| `sparkplug-server` | `serve(TcpListener, AppState, shutdown)`; `router(AppState)` | OpenAI JSON schema, Tekken v15 prompt rendering, reasoning and tool-call parsing, SSE framing, stop strings, Prometheus text |
| `sparkplug-otlp` | `Exporter::start(Arc<Telemetry>, ExporterConfig)`, `finish(grace)` | OpenTelemetry traces from the span ring, OTLP over HTTP with JSON, batching, retries, a bounded queue (ADR-007) |
| `sparkplug-cli` | the `sparkplug` binary | argument parsing, wiring, bench suites, exit codes |

**External dependencies** (deliberately few): `tokio`, `axum`, `serde`/`serde_json`, `clap`, `libc`
(`mmap`, `mlock2`, `madvise`), `blake3`, `crc32c`, `fancy-regex` (the Tekken split pattern uses look-ahead),
`rayon`, `tracing` and `tracing-subscriber`, `smallvec`, `socket2`, `base64`, `png` and `zune-jpeg` (the files of
pictures), `futures-core`, `tempfile`.
The build needs no Python, PyTorch or bindgen. The private crate `sparkplug-cuda-abi` uses `cc` to check the
headers in `sparkplug-cuda/include/` against `sparkplug-core` in every build, including CPU and check-only builds.
A Rust edit in core reruns these checks without recompiling the kernels. Both build scripts watch the headers.

**Build.** `sparkplug-cuda/build.rs` compiles each `kernels/*.cu` and `shim/rt.cpp` with
`nvcc -arch=sm_121a -O3 -std=c++17 -Xcompiler -fPIC` (the baseline's flags `[WT:w25/Makefile]`), archives
them into one static library, and links `cudart`. The feature `cuda` is off by default; without it the
workspace builds with the reference backend only (CI on machines without a GPU, and all seam-S1 and
seam-S3 tests). With it, `SPARKPLUG_CUDA_CHECK_ONLY=1` skips `nvcc` and type-checks the Rust code behind the
feature, as CI does ([tools/ci](../tools/ci/README.md)); the kernels are then not compiled. `NVCC`, `CUDA_HOME`
or `CUDA_PATH` say where the toolkit is (default `/usr/local/cuda`), `SPARKPLUG_CUDA_ARCH` names another
architecture, and `SPARKPLUG_NVCC_FLAGS` adds flags. Every kernel object is disassembled and checked for a known
miscompile of `ptxas`, which fails the build; `SPARKPLUG_SKIP_SASS_LINT=1` skips the check.

---

## 3. Interfaces

Signatures below are those of `sparkplug-core`, whose doc comments say more. Types elided for brevity
(`TokenId = u32`, `Position = u64`, `BlockIdx = u16`) live in `sparkplug-core::ids`.

### 3.1 `Engine` — the deep module

```rust
pub struct Engine { /* handle: bounded command channel to the engine thread + shared stats */ }

impl Engine {
    /// Loads nothing itself: wiring is done by the caller, so tests can inject any adapter.
    pub fn open(cfg: EngineConfig, parts: EngineParts) -> Result<Engine, EngineError>;
    /// The same with a drafter on the host, which proposes tokens from the text (V2_SPEC_TREE.md §7.1).
    pub fn open_with_drafter(cfg: EngineConfig, parts: EngineParts, drafter: Option<HostDrafterFactory>)
        -> Result<Engine, EngineError>;
    /// Enqueues a request. Fails immediately if the FIFO admission queue is full or the engine is not Ready/Busy.
    pub fn submit(&self, req: GenerateRequest) -> Result<Generation, Rejected>;
    pub fn info(&self) -> &ModelInfo;
    pub fn config(&self) -> &EngineConfig;
    /// Whether the engine thread runs on `EngineConfig::engine_cpus`, or why not; `None` if it was given none.
    pub fn pinned(&self) -> Option<&std::io::Result<()>>;
    pub fn health(&self) -> Health;
    /// Resolves with the fault once the engine has failed (§7.1).
    pub async fn failed(&self) -> EngineError;
    /// Resolves once more than `seen` requests have ended for a numeric fault (§9.4).
    pub async fn numeric_faults(&self, seen: u64) -> u64;
    pub fn stats(&self) -> EngineStats;
    /// Telemetry registry: histograms, counters, span ring (ADR-007). Shared with `/metrics` and `--trace-out`.
    pub fn telemetry(&self) -> &Arc<Telemetry>;
    /// Whether a request still waits in the queue, and the transitions it has made (§7.2).
    pub fn is_queued(&self, id: RequestId) -> bool;
    pub fn request_log(&self, id: RequestId) -> Vec<RequestState>;
    /// Stops admitting, lets the active requests finish until `deadline`, then cancels them.
    pub fn shutdown(self, deadline: Duration) -> Result<(), EngineError>;
    /// `shutdown` for an engine that is shared.
    pub fn drain(&self, deadline: Duration) -> Result<(), EngineError>;
}

pub struct EngineParts {
    pub arch:    Arc<dyn ModelArch>,
    pub weights: Arc<dyn WeightStore>,
    pub backend: Box<dyn Backend>,
    pub pool:    Box<dyn StatePool>,
}

pub struct EngineConfig {
    pub max_context: u32,          // default 131_072, up to 524_288 private or 1_048_576 paged
    pub default_k: u8,             // 0..=7, within the model's max_k; default 2
    pub max_concurrency: u32,      // default 8, 1..=16: requests active at once (ADR-003 revised)
    pub step_batch: u32,           // default 16, 1..=16: the most decoding slots one step program advances
    pub k_policy: KPolicy,         // Priced (default): the engine picks K, up to default_k, program by program | Fixed
    pub full_k_batch: u32,         // default 3: under Fixed, a program over more slots makes one draft for each
    pub host_drafts: HostDraftConfig, // max_k 7: the longest window of drafts from the host
    pub queue_capacity: usize,     // default 8: requests waiting beside the active ones (§7.3)
    pub max_prefill_rows: u32,     // default 8_192 (Spark A Track 2: +4.25 % at 8K prefill)
    pub interleaved_prefill_rows: u32, // default 1_024: rows read between two tokens of the streams (§7.3)
    pub layered_prefill_rows: u32, // default 0 (off): rows of a pass cut between blocks while streams decode (§7.3)
    pub expert_ring: bool,         // default false: K07 through a ring that stays in the L2 (CUDA_KERNELS.md K07)
    pub precapture: Precapture,    // Default | All | None
    pub router: RouterConfig,      // pruning on: min_k 6, cum_mass 0.90, unpruned_blocks [27]
    pub head: HeadConfig,          // screen and draft_screen on: margin 10.0, cap 512, audit_every 128
    pub cache: CacheConfig,        // slots 8, checkpoint_budget 4 GiB, anchor_interval 4_096, turn_keep 8, fork_threshold 0.5
    pub telemetry: TelemetryConfig,// enabled: true, ring_capacity 16_384 spans (ADR-007)
    pub runtime_profile: RuntimeProfile, // Auto (default) | Moe | Dense (ADR-011)
    pub packed_scales: bool,       // default false: pack the scales of MXFP4 experts at start (ADR-013 §4)
    pub w2_columns: bool,          // default true: recipe mxfp4, W2 of the experts by column (CUDA_KERNELS.md K08)
    pub dual_stream: bool,         // default true: routed experts beside the mixer (ADR-013 §3)
    pub reuse_draft_selection: bool, // default false: draft passes after the first run no indexer (`--mtp-reuse-selection`)
    pub engine_cpus: Option<CpuSet>, // default None: the cores of the engine thread (§4)
}

pub struct GenerateRequest {
    pub prompt: Vec<TokenId>,           // fully rendered, BOS included
    pub prediction: Vec<TokenId>,       // a text the answer will repeat, for the drafter on the host; may be empty
    pub max_new_tokens: u32,
    pub sampling: SamplingParams,       // temperature, top_p, top_k, min_p, seed, penalties, logit_bias
    pub stop_token_ids: SmallVec<[TokenId; 4]>,
    pub k: Option<u8>,                  // None → EngineConfig::k_policy, up to default_k
    pub logprobs: Option<u8>,           // top-N logprobs per emitted token; forces the host sampler
    pub cache: CachePolicy,             // UseAndStore | UseOnly | Bypass
    pub ignore_eos: bool,               // benches only: run to max_new_tokens
    pub constraint: Option<Box<dyn Constraint>>, // what the text may be: structured output (ADR-015)
    pub trace: Option<TraceContext>,    // the caller's span, which the exported trace continues (ADR-007)
    pub stream: bool,                   // the client reads while it is written; only the telemetry uses it
}

/// Dropping a `Generation` cancels the request, as does `cancel()`.
pub struct Generation { pub id: RequestId, pub events: tokio::sync::mpsc::Receiver<Event>, /* private */ }

pub enum Event {
    Started  { prompt_tokens: u32, cached_tokens: u32, queue_wait: Duration },
    Tokens   { ids: SmallVec<[TokenId; 8]>, logprobs: Option<Vec<TokenLogprobs>> },   // one per step
    Finished { reason: FinishReason, usage: Usage, timings: Timings },
    Failed   (EngineError),
}
pub enum FinishReason { Stop, Length, Cancelled }
```

The engine is token-in, token-out. Text — chat templates, stop strings, reasoning and tool-call parsing,
detokenisation — belongs to `sparkplug-server`, which keeps the engine's interface this small.

### 3.2 `ModelArch`

An architecture is a *program over kernel families*. It never executes anything: it emits launcher calls
into a `Backend`, which is why one emission path serves eager execution, graph capture and the CPU oracle.

```rust
pub trait ModelArch: Send + Sync + 'static {
    fn id(&self) -> ArchId;
    fn spec(&self) -> &ArchSpec;
    /// Every (role, layer, format, shape) the architecture needs for a recipe. A test holds the converter's inventory to
    /// this list, and opening an artifact compares it with that inventory (WEIGHT_FORMAT.md §9 rule 8).
    fn required_tensors(&self, recipe: RecipeId) -> Vec<TensorReq>;
    /// Per-token and per-sequence state sizes; drives StatePool sizing and the prefix cache.
    fn state_geometry(&self) -> StateGeometry;
    /// Sizes of all activation scratch for the given limits; allocated once at start-up.
    fn scratch_plan(&self, limits: &Limits) -> ScratchPlan;
    /// Shrinks a plan to what K07's ring needs (`--expert-ring`); by default nothing changes.
    fn plan_for_ring(&self, plan: &mut ScratchPlan, limits: &Limits, ring: ExpertRing) { }
    /// Adds the operand scratch of K04's FP8 path for the classes named (`--prefill-fp8`); by default nothing changes.
    fn plan_for_fp8(&self, plan: &mut ScratchPlan, limits: &Limits, classes: PrefillFp8) { }
    /// Resolves tensors and scratch into a bound program. Fails if a tensor of this structure is missing. The structure
    /// was read from the tensors present, so it is the check at open that finds every missing one.
    fn bind(&self, weights: &dyn WeightStore, scratch: &ScratchMap, recipe: RecipeId)
        -> Result<Box<dyn BoundArch>, ArchError>;
    /// The most slots one step program advances (`StepShape::entries`): 1 unless the architecture says more, because a
    /// program that overlooks the entries would leave the other slots whatever its scratch held.
    fn max_step_entries(&self) -> u32 { 1 }
    /// Whether every row of the recurrent state stands where its position says, as in a ring of the K and V of layers
    /// with a window: then a refused draft leaves nothing to put back, and the state ring has one entry.
    fn state_by_position(&self) -> bool { false }
    /// What the program launches beyond K01–K14 (§3.6). An engine does not open on a backend that lacks it.
    fn needs_dense_kernels(&self) -> bool { false }
    fn needs_v3(&self) -> Vec<V3Op> { vec![] }
}

pub trait BoundArch: Send {
    /// One prefill pass over `rows.len ≤ max_prefill_rows` positions starting at `rows.start`.
    fn emit_prefill(&self, rows: PrefillRows, sink: &mut dyn Backend) -> Result<(), ArchError>;
    /// Programs that isolate each segment can share the projections of a packed pass.
    fn packs_prefill(&self) -> bool;
    fn emit_prefill_pass(&self, pass: PrefillPass<'_>, sink: &mut dyn Backend) -> Result<(), ArchError>;
    fn prefill_parts(&self) -> u32; // 1: a pass cannot be cut between blocks (§7.3)
    fn emit_prefill_parts(&self, pass: PrefillPass<'_>, parts: PassParts, sink: &mut dyn Backend) -> Result<(), ArchError>;
    /// One decode step, or one part of it when the sampler runs on the host.
    fn emit_step(&self, shape: StepShape, sink: &mut dyn Backend) -> Result<(), ArchError>;
    /// Where a program leaves the full head's logits and the sampled tokens.
    fn outputs(&self) -> ProgramOutputs;
    /// Turns the Q2 screen on for `Screen` and `Audit` steps; false when the artifact has none.
    fn enable_screen(&mut self, margin: f32, cap: u32) -> bool;
    /// The same for the drafter's head (lever L1), for which the program may build a screen through `backend`.
    fn enable_draft_screen(&mut self, backend: &mut dyn Backend, margin: f32, cap: u32) -> Result<bool, ArchError>;
    /// Steps fork the backend around what may run beside a block's mixer (ADR-013 §3); false when there is nothing.
    /// Draft passes after the first reuse the selection of the first (`--mtp-reuse-selection`); false without such a drafter.
    fn reuse_draft_selection(&mut self) -> bool;
    fn enable_dual_stream(&mut self) -> bool;
    /// Packs the scales of MXFP4 experts where they are (`--packed-scales`, ADR-013 §4).
    fn pack_scales(&mut self, backend: &mut dyn Backend) -> Result<PackedScales, ArchError>;
    /// Stores W2 of the experts by column where they are, if the trunk's are MXFP4 (CUDA_KERNELS.md K08).
    fn store_w2_columns(&mut self, backend: &mut dyn Backend) -> Result<W2Columns, ArchError>;
    /// Prefill calls of these classes ask for K04's FP8 path from now on (`--prefill-fp8`); returns those the program has.
    fn enable_prefill_fp8(&mut self, classes: PrefillFp8) -> PrefillFp8;
}

pub struct ArchSpec {
    pub name: &'static str,          // "nemochonk_nano"
    pub vocab_size: u32,             // 262_144
    pub d_model: u32,                // 3_072
    pub n_blocks: u16,               // 40
    pub max_context: u32,            // max_position_embeddings up to 1_048_576, or 524_288 if absent
    pub max_k: u8,                   // 2 by default, up to 7 (WindowLimits, --mtp-k); 0 without a drafter
    pub max_window_k: u8,            // the most drafts a window holds, whoever makes them; at least max_k
    pub bos: TokenId, pub eos: TokenId,
    pub dialect: ChatDialect,        // MistralV15
}

pub struct StateGeometry {
    pub kv_layers: u16,              // 9  (8 DSA mixers + the MTP block)
    pub kv_row_bytes: u32,           // 528
    pub index_key_bytes: u32,        // 132
    pub recurrent_bytes: u64,        // 28_409_856 (all 32 GDP mixers); 0 for a pure-attention model
    pub checkpoint_grid: u32,        // 64
    pub ring_entries: u8,            // max_k + 2, at least 4 (WindowLimits)
}

pub struct StepShape { pub entries: u8, pub k: u8, pub head: HeadMode, pub part: StepPart, pub drafter: Drafter }   // entries: slots
pub enum HeadMode { Screen, Full, Audit }               // Audit = Screen plus the full logits, for the host to compare
pub enum StepPart { Whole, TargetOnly, DraftOnly, HeadOnly }   // Whole = single fused step graph
pub enum Drafter { Off, Track, Draft(u8) }              // nothing; the MTP block's KV rows only; then n drafts
pub struct PrefillRows { pub start: Position, pub len: u32, pub checkpoints: GridBitmap, pub ring_in: u32, pub ring_out: u32, pub mtp: bool }
```

`StepPart` names the pieces a step is cut into when the host has to act in the middle: `TargetOnly` is
the trunk and the head; `DraftOnly` is everything after sampling, from the tokens the host wrote to
`ProgramOutputs::sampled`; `HeadOnly` is the full head alone over the final hidden vectors the trunk
left, for a step whose Q2 screen overflowed. `Drafter::Track` keeps the MTP block's KV rows whole in a
step that wants no drafts. `PrefillRows.mtp` does the same for one prefill segment. A single segment
uses one extra id ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §2.2). A packed pass with MTP puts a second
array after the input ids. Each row there holds the next token of its own prompt, including at a split.

`StateGeometry` is what makes the trait honest about version 2: an architecture without recurrent state, as
the dense GQA models are, reports `recurrent_bytes = 0`. Then there are no checkpoints, a prefix resumes at any
position, and the prefix cache is plain KV-prefix reuse without a line of change in `sparkplug-core`.

### 3.3 `WeightStore`

```rust
pub trait WeightStore: Send + Sync {
    fn arch_id(&self) -> ArchId;
    fn recipe(&self) -> RecipeId;
    /// The tensor for a role in a block (`layer = None` for model-wide tensors).
    fn tensor(&self, role: TensorRole, layer: Option<BlockIdx>) -> Result<TensorView<'_>, WeightError>;
    fn tensors(&self) -> &[TensorDesc];
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]>;      // Params | TokenizerJson | TokTab | Provenance
    fn residency(&self) -> Residency;                         // Registered | Pageable | Pinned | Device | Hybrid | HostOnly
    fn total_bytes(&self) -> u64;
    fn payload_region(&self) -> HostRegion;                   // what a backend adopts before kernels read tensors
}

pub struct TensorView<'a> {
    pub desc: &'a TensorDesc,       // the 128-byte record of WEIGHT_FORMAT.md §3.3
    pub host: &'a [u8],             // readable by the CPU (reference backend, verification); empty for Device residency
    pub device_addr: u64,           // address a kernel dereferences; for HostOnly that of `host`
}
```

Adapters: `MmapStore` (a `.splug` file through a residency tier, [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7)
and `MemStore` (a `Vec<u8>` holding a complete artifact image; `HostOnly`).

### 3.4 `StatePool`

```rust
pub trait StatePool: Send {
    fn geometry(&self) -> &StateGeometry;
    /// Finds the cached prefix with the deepest restore point, restores its GDP state into the ring, and
    /// returns a lease. Never fails for lack of a match: it returns a cold lease.
    /// A request that `drafts` resumes only where the prefix has the drafter's KV rows.
    fn acquire_for(&mut self, prompt: &[TokenId], policy: CachePolicy, drafts: bool, sink: &mut dyn Backend)
        -> Result<SlotLease, StateError>;
    /// `acquire_for` a request that writes every row there is.
    fn acquire(&mut self, prompt: &[TokenId], policy: CachePolicy, sink: &mut dyn Backend) -> Result<SlotLease, StateError>;
    /// Where the prompt would resume from a RAM tier or an SSD, if that is further than `at`, where a slot has it.
    fn beyond_slots(&self, prompt: &[TokenId], at: Position, drafts: bool) -> Option<Position> { None }
    /// How much of a slot's history, from its first token on, has the drafter's KV rows.
    fn drafted(&self, slot: SlotId) -> Position;
    /// Records that positions `< upto` of the leased slot are final, with their token ids.
    fn commit(&mut self, lease: &mut SlotLease, tokens: &[TokenId], upto: Position);
    /// Rows of the prefill pass at `start`: fewer than `max_rows` if it would cross more checkpoints than it can write.
    fn prefill_pass_rows(&self, lease: &SlotLease, start: Position, max_rows: u32) -> u32;
    /// Which grid positions inside `[start, start+len)` the pool wants a GDP checkpoint for.
    fn wanted_checkpoints(&self, lease: &SlotLease, start: Position, len: u32) -> GridBitmap;
    /// Where a prefill pass writes them, and how they get from there into the store: those of a segment of a
    /// packed pass start at `record`.
    fn checkpoint_staging(&self) -> Dev;
    fn absorb_checkpoints(&mut self, lease: &mut SlotLease, positions: &[Position], sink: &mut dyn Backend)
        -> Result<(), StateError>;
    fn absorb_checkpoints_at(&mut self, lease: &mut SlotLease, record: usize, positions: &[Position], sink: &mut dyn Backend)
        -> Result<(), StateError>;
    /// Stores the GDP state currently in ring entry `ring_entry` as the checkpoint at grid position `at`.
    fn store_checkpoint(&mut self, lease: &mut SlotLease, at: Position, kind: CheckpointKind,
                        ring_entry: u8, sink: &mut dyn Backend) -> Result<(), StateError>;
    /// Ends the lease. `Outcome::Faulted` evicts the slot, and whatever was copied out of it (§9.4).
    fn release(&mut self, lease: SlotLease, outcome: Outcome);
    /// What the request of the lease says about keeping its state once it has ended (§8.2); by default nobody listens.
    fn retain(&mut self, lease: &SlotLease, hint: &CacheRetention) {}
    /// One bounded unit of the work the pool keeps for idle time (ADR-008); by default there is none.
    /// Returns how long the engine may wait for a request before it calls again, `None` if nothing is left.
    fn maintain(&mut self, backend: &mut dyn Backend) -> Option<Duration> { None }
    fn slot_view(&self, lease: &SlotLease) -> SpkSlotView;     // device addresses written to the slot's record
    fn stats(&self) -> PoolStats;
    fn history(&self, slot: SlotId) -> Vec<TokenId>;           // the committed tokens of a slot
    fn checkpoints(&self, slot: SlotId) -> Vec<(Position, CheckpointKind, Dev)>;
}

pub struct SlotLease { pub slot: SlotId, pub restored_to: Position, pub shared_prefix: Position, pub ring_base: u32, /* private */ }
pub enum CheckpointKind { Tail, Turn, Anchor }
```

Adapters: `HostStatePool` (arenas from the backend's own allocator: device memory on CUDA, plain heap
memory on the reference backend; with `--kv-pool` one pool of pages that the slots share) and `SsdStatePool`
(`sparkplug-ssd-cache`), which puts the SSD prefix cache behind another pool. The retention and matching *policy* is in `sparkplug-core::state`.

### 3.5 `Sampler`

```rust
pub trait Sampler: Send {
    /// Can this sampler honour these parameters? (The graph sampler declines logprobs, logit bias, penalties,
    /// temperature > 1, and min_p < 0.005 with temperature > 0.)
    fn supports(&self, p: &SamplingParams, logprobs: Option<u8>) -> bool;
    fn site(&self) -> SamplerSite;                              // InGraph | Host
    /// Writes the per-request fields of the step control block.
    fn configure(&mut self, p: &SamplingParams, ctl: &mut SpkStepCtl);
    /// Host site only: turn the rows' logits into tokens. `history` — the prompt and the emitted tokens
    /// before row 0 — is for penalties; a row counts the tokens sampled for the rows before it.
    fn sample(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>)
        -> SmallVec<[Sampled; 4]>;
    /// The same tokens without their log-probabilities, which can take less time.
    fn tokens(&mut self, logits: LogitRows<'_>, positions: &[Position], history: History<'_>)
        -> SmallVec<[TokenId; 8]>;
    /// Host site only: a token for one row from those of `mask` alone; `None` if it has none (ADR-015).
    fn token_among(&mut self, logits: &[f32], mask: &[u64], position: Position, history: History<'_>)
        -> Option<TokenId>;
}
```

Adapters: `GraphSampler` (kernel family K14; `sample` is never called) and `HostSampler`, which samples
from FP32 logits in host memory: the head writes them to device memory, and `HostHead::read`
(`engine/host.rs`) copies them, a megabyte a row. The engine picks `GraphSampler` when it `supports` the
request and the Q2 screen is eligible, otherwise `HostSampler` with `HeadMode::Full` and a split step.
Both draw the uniform variate for position `p` from Philox4x32-10 keyed by the request seed with counter
`p`, so the two adapters produce the same token from the same distribution and seed.

As built (M2): the engine picks `GraphSampler` when it `supports` the request and either the request
is greedy or the backend's K14 draws (`DeviceCaps.in_graph_stochastic`: the reference backend and,
since M2, CUDA). K14 draws from the screen's candidates or from the full logits, so one thing is the host's for a request K14 samples: a step whose screen overflowed in a
row the step emits (rows `0 ..= commit_row`: a row after the first rejected draft emits nothing; on the
device, [M2_NOTES.md](M2_NOTES.md) §8) or failed its audit, or whose draw kept more tokens than K14's
working set holds
([CUDA_KERNELS.md](CUDA_KERNELS.md) K14). It uses `sampler::sample_logits` with the request's
parameters, seed and positions ([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §2.5); the weights of both sites
come from one `numerics::exp64`, so they draw the same token from the same logits.

### 3.6 `Backend`

```rust
pub trait Backend: Send {
    fn caps(&self) -> &DeviceCaps;
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError>;     // State | Scratch | Control | Staging
    fn free(&mut self, buf: Buf);
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError>;  // → device address
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError>;      // enqueued, ordered
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError>;            // from the host, ordered
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError>;          // to the host, after a sync
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError>;           // enqueue one launcher
    fn begin_graph(&mut self) -> Result<(), BackendError>;
    fn end_graph(&mut self) -> Result<GraphId, BackendError>;
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError>;
    fn sync(&mut self) -> Result<(), BackendError>;
    // The others have a default, for a backend that has nothing better:
    //   capture                     abort_graph
    //   dual stream (ADR-013 §3)    fork, lane(side), join, lanes_overlap
    //   loading                     device_info, host_ptr, release, advise_read_mostly, stream_read, stream_copy, crc32c
    //   what the kernels take       max_window_rows, max_program_rows, expert_ring
    //   packed scales (ADR-013 §4)  s2_pack
    //   W2 by column (K08)          w2_columns
    //   dense models (K15, K16)     has_dense_kernels, launch_dense
    //   draft trees                 has_tree_kernels, launch_tree
    //   Qwen4 MoE, Muse-Glimmer     supports_v3, launch_v3
}

pub enum KernelCall<'a> {                      // 14 variants ↔ 14 kernel families
    EmbedGather(&'a SpkEmbedGatherArgs),   ResidNorm(&'a SpkResidNormArgs),
    LinearDecode(&'a SpkLinearArgs),       LinearPrefill(&'a SpkLinearArgs),
    RouterTopk(&'a SpkRouterArgs),         W25Decode(&'a SpkExpertArgs),
    W25Prefill(&'a SpkExpertArgs),         Mxfp4Moe(&'a SpkExpertArgs),
    GdpDecode(&'a SpkGdpDecodeArgs),       GdpPrefill(&'a SpkGdpPrefillArgs),
    DsaIndex(&'a SpkDsaIndexArgs),         SmqaAttend(&'a SpkSmqaArgs),
    HeadScreen(&'a SpkHeadArgs),           SampleVerify(&'a SpkSampleArgs),
}
```

The last three rows of the list are the reference backend's alone: the CUDA backend has no kernels for dense
models, draft trees, Qwen4 MoE or Muse-Glimmer yet ([ADR-011](ADRs/ADR-011-dual-runtime-profiles-moe-dense.md),
[ADR-014](ADRs/ADR-014-muse-qwen4.md), [V2_SPEC_TREE.md](V2_SPEC_TREE.md)), and an engine for such a model does
not open on it.

`ReferenceBackend` executes each call immediately in scalar Rust and treats `begin_graph`/`end_graph`/
`run_graph` as record-and-replay of the call list, so graph-shaped control flow is testable without a GPU.

### 3.7 `Tokenizer`

```rust
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, out: &mut Vec<TokenId>);                 // ordinary text only; no specials
    fn special(&self, name: &str) -> Option<TokenId>;                     // "[INST]", "[THINK]", …
    fn decode_stream(&self) -> Box<dyn StreamDecoder>;                    // holds back incomplete UTF-8
    fn is_special(&self, id: TokenId) -> bool;
    fn vocab_size(&self) -> u32;
    fn token_bytes(&self, id: TokenId) -> Vec<u8>;                        // of a regular token; empty for specials
}
```

---

## 4. Threads and ownership

| Thread | Owns | Does |
|---|---|---|
| **Engine thread** (one OS thread) | the CUDA context and stream, the `Backend`, the `StatePool`, the bound architecture, the slot table of active requests | every FFI call; admission and the batch tick |
| Draw workers, up to three, from the first step on in which the host samples for several slots | a request of the engine thread's, lent for as long as its tokens are drawn | draw tokens and find log-probabilities beside the engine thread, which waits for them (§9.3) |
| Tokio workers | HTTP connections, tokenizer use, parsers | render prompts, tokenise, detokenise, frame SSE |
| Converter pool (`convert` only) | — | CPU quantisation and packing |
| Flight recorder (`--trace-out` only) | the JSONL file | drains the telemetry span ring every 2 ms; never blocks the engine thread |
| Trace exporter (`--otlp-endpoint` only), two threads | the connection to the collector | one reads the span ring every 50 ms and builds traces, the other sends them; neither blocks the engine thread |
| SSD writer (`--ssd-cache` only), with a pool of four that hash | the log segments and the manifest | writes and evicts what the engine thread copied out of the slots (§8.5), which never waits for a write |

The FIFO queue is the bounded command channel into the engine thread: there is no lock around the model.
The engine thread admits requests from it in arrival order while fewer than
`min(max_concurrency, slots)` are active and runs one **tick** at a time: a prefill pass for a request whose
prompt is not read yet, or for a few with little left to read, then a decode step for every request that
decodes (§7.3). The decoding requests of a tick share as few step programs as their needs allow, a
`BatchPlan` each (slot ids, window, drafter) — continuous batching without a separate scheduler thread
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised). With one active
request the tick is the **B = 1 fast path**: its plan is one program with one entry, the slot record is rewritten
only when the resident request changes, and the control block then or when the host has changed something in it.
Telemetry is recorded by the engine thread into
lock-free atomics and a seqlock span ring (< 0.5 % overhead, [ADR-007](ADRs/ADR-007-telemetry.md)). All CUDA calls come from one thread, so no CUDA object is ever shared. The baseline pins
its server to cores 5–9 and 15–19 (`taskset -c 5-9,15-19` `[STUDY, deploy-vllm-sanitized.json]`), the ten
cores that report CPU part `0xd85` `[MEASURED: /proc/cpuinfo]`. sparkplug pins only where it is asked to
(`--cpu-affinity`, [OPS_DEPLOY.md](OPS_DEPLOY.md) §4). With `auto`, the engine thread has the fast cores of one
L3 cluster, 15–19 on a GB10, and the rest of the process those of the other, 5–9. A thread begins with the cores
of the one that makes it: so the thread that opens the engine takes those of the rest before it makes any
other, and the engine thread takes its own before anything else. What that is worth has not been timed on the GPU.

---

## 5. The FFI

The C interface is one header, `crates/sparkplug-cuda/include/sparkplug_cuda.h`: **20 runtime
functions + 16 launchers = 36 functions** (15 runtime functions as designed, the residency probe's
`spk_rt_stream_read`, added in M0 pass 3, three for the dual stream, added in M2, and `spk_rt_crc32c`, with
which the loader checks device copies of the weights; a launcher for each of the 14 kernel families, and two for
the EAGLE-3 drafter's forms of K02 and of K03 and K04). `sparkplug_m2.h` beside it adds eight: the step-graph
glue, the variants of levers L1, L2 and L4 and a test's view of K14's weights
([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md)). `sparkplug_s2.h` adds one, `spk_rt_s2_pack`, which packs the
scales of MXFP4 experts when a model is loaded
([ADR-013](ADRs/ADR-013-eagle3-3tap-dualstream-mxfp4s2.md) §4), and `sparkplug_columns.h` one, `spk_rt_w2_columns`,
which then stores their W2 by column ([CUDA_KERNELS.md](CUDA_KERNELS.md) K08). Nothing else crosses the language line. All structs are plain
old data, fixed layout, little-endian, with explicit padding. For the structs of `sparkplug_cuda.h`, `SpkS2Stats`
and `SpkColumnsStats`, `sparkplug-cuda-abi/build.rs` emits C assertions for every size and field offset against
the Rust `#[repr(C)]` mirrors in `sparkplug-core::backend`. Unit tests hold the two of the step graph to theirs
(`step_graph/glue.rs`).

### 5.1 Common types

```c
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
  uint32_t reserved[6];             /* registers/SM, shared memory/SM, shared memory/block, threads/SM, L2 bytes, 0 */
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
  uint64_t aux;                     /* by format. W25Q2: the WHT's sign mask. MXFP4_S2: byte of a record at which its
                                     * S2 region begins. MXFP4: 0, or the address of the S2 planes of record 0, or
                                     * 1: W2 is stored by column */
} SpkWeight;

/* SpkWeight.format: the TensorFormat values of WEIGHT_FORMAT.md §3.3 that kernels read. */
enum { SPK_FMT_RAW_BF16 = 1, SPK_FMT_RAW_F32 = 2, SPK_FMT_RAW_U32 = 3, SPK_FMT_INT4G32_T16 = 16,
       SPK_FMT_MXFP8_T16 = 17, SPK_FMT_W25Q2 = 18, SPK_FMT_MXFP4 = 19, SPK_FMT_Q2G64_CODES = 20,
       SPK_FMT_Q2G64_PARAMS = 21, SPK_FMT_MXFP4_S2 = 22 };
enum { SPK_CTL_IN_DRAFT_CONFIDENCE = 1u << 1 };         /* SpkStepCtl.flags_in */
enum { SPK_CTL_SCREEN_OVERFLOW = 1u, SPK_CTL_STOP_HIT = 2u, SPK_CTL_NUMERIC_FAULT = 4u };   /* SpkStepCtl.flags_out */

enum { SPK_REG_MAPPED = 1u, SPK_REG_READ_ONLY = 2u };
enum { SPK_MEM_STATE = 0, SPK_MEM_SCRATCH = 1, SPK_MEM_CONTROL = 2,    /* CONTROL: exchanged with the host by spk_rt_copy */
       SPK_MEM_STAGING = 3 };                                           /* pinned: one address valid on both sides */
enum { SPK_ADVISE_READ_MOSTLY = 1 };

enum { SPK_MAX_BATCH = 16, SPK_FULL_K_ENTRIES = 3 };    /* slots that decode at once; the most that draft at the requests' K */
enum { SPK_MAX_ENTRIES = 16, SPK_STEP_ROWS = 32 };      /* entries of one step program, and the rows of all its windows */
#define SPK_STAGING_BYTES 16777216ull
```

### 5.2 Runtime functions (20)

```c
SpkStatus   spk_rt_probe(SpkDeviceInfo* out);                    /* cudaDeviceGetAttribute only; no context */
SpkStatus   spk_rt_create(uint32_t flags, SpkRt** out);          /* context on device 0, the stream and its side stream */
void        spk_rt_destroy(SpkRt* rt);
SpkStatus   spk_rt_register(SpkRt* rt, void* host, uint64_t bytes, uint32_t flags, void** dev);
                                                                 /* cudaHostRegister + cudaHostGetDevicePointer */
SpkStatus   spk_rt_unregister(SpkRt* rt, void* host);
SpkStatus   spk_rt_alloc(SpkRt* rt, uint64_t bytes, uint32_t mem_class, void** host, void** dev);
SpkStatus   spk_rt_free(SpkRt* rt, void* dev, uint32_t mem_class);
SpkStatus   spk_rt_copy(SpkRt* rt, void* dst, const void* src, uint64_t bytes);   /* cudaMemcpyAsync on the stream */
SpkStatus   spk_rt_advise(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t advice);  /* cudaMemAdvise; tier A' only */
SpkStatus   spk_rt_graph_begin(SpkRt* rt);                       /* cudaStreamBeginCapture */
SpkStatus   spk_rt_graph_end(SpkRt* rt, SpkGraph** out);         /* cudaStreamEndCapture + cudaGraphInstantiate;
                                                                  * out == NULL: discards the capture */
SpkStatus   spk_rt_graph_launch(SpkRt* rt, SpkGraph* g);         /* cudaGraphLaunch */
void        spk_rt_graph_destroy(SpkRt* rt, SpkGraph* g);
SpkStatus   spk_rt_sync(SpkRt* rt);                              /* cudaStreamSynchronize */
const char* spk_rt_last_error(SpkRt* rt);                        /* valid until the next call on rt */
SpkStatus   spk_rt_fork(SpkRt* rt);                              /* dual stream (ADR-013 §3): fork the side stream */
SpkStatus   spk_rt_lane(SpkRt* rt, uint32_t side);               /* where launches go: 0 the stream, 1 the side */
SpkStatus   spk_rt_join(SpkRt* rt);                              /* join the side back, return to lane 0 */
SpkStatus   spk_rt_stream_read(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t blocks,
                               void* copy_to, uint64_t* checksum, double* seconds);
                                                                 /* streaming read (and copy) of a range; waits */
SpkStatus   spk_rt_crc32c(SpkRt* rt, const void* dev, uint64_t bytes, uint32_t* crc);
                                                                 /* CRC32C of a range as a kernel reads it; waits */
```

**As built (M0 pass 3, M1).** STATE, SCRATCH and CONTROL are `cudaMalloc` memory: a kernel that touches
host-mapped memory pays 2–3 µs and a device atomic on it 0.4 µs, which a step of several hundred
launches cannot afford. The host therefore reads and writes control blocks through `spk_rt_copy`
(about 4 µs), and a launcher never reads device data. SCRATCH and CONTROL start zeroed; STATE does not.
STAGING is pinned memory for bulk transfers. `spk_rt_stream_read` is the residency probe and, with
`copy_to`, the loader's bulk copy ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.6).

### 5.3 The step control block, the slot records and the batch view

All three live in `SPK_MEM_CONTROL` memory at addresses fixed for the life of the engine; step graphs bake
those addresses in. The host writes the "in" part when a request takes the entry and when it has changed
something there, such as the drafts of a window; the device advances it every step and writes the "out" part.

```c
typedef struct SpkStepCtl {                 /* 512 bytes */
  /* in: host at request start; advanced by verify_commit and the drafter each step */
  uint64_t request_seed;        /*   0 */
  uint64_t position;            /*   8  absolute position of row 0 */
  uint32_t rows;                /*  16  M = 1 + K */
  uint32_t k_drafts;            /*  20 */
  uint32_t window_ids[8];       /*  24  [last emitted token, d1, …] */
  uint32_t slot_of_row[8];      /*  56  slot of each row; B = 1: every row = slot_id */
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
  uint32_t slot_id;             /* 192  slot this control block drives */
  uint32_t batch_index;         /* 196  its index in the batch view (0 at B = 1) */
  const struct SpkBatchView* batch; /* 200  NULL on the B = 1 fast path */
  uint8_t  pad0[32];            /* 208 */
  uint64_t draft_records;       /* 240  SpkDraftGen[2] of this slot, 0 without sampled drafts */
  float    draft_temperature;   /* 248  of the draft head; 0 = drafts are the most likely token */
  uint32_t draft_gen;           /* 252  in/out: which of the two holds the drafts in window_ids */
  /* out: device, every step */
  uint32_t n_emit;              /* 256  1 + n_acc, truncated at a stop token */
  uint32_t n_acc;               /* 260 */
  uint32_t emit_ids[8];         /* 264 */
  uint32_t next_drafts[8];      /* 296 */
  uint32_t commit_row;          /* 328 */
  uint32_t flags_out;           /* 332  bit 0 SCREEN_OVERFLOW, bit 1 STOP_HIT, bit 2 NUMERIC_FAULT */
  uint64_t prev_position;       /* 336  position of row 0 of the step just executed */
  uint32_t cand_count[8];       /* 344 */
  uint32_t active_routes;       /* 376  routes kept by the trunk's routers this step */
  uint32_t prev_ring_base;      /* 380 */
  uint8_t  pad1[100];           /* 384 */
  float    draft_confidence[7]; /* 484  L1 top probability for window_ids[1..7], zero if absent */
} SpkStepCtl;

typedef struct SpkSlotView {                /* 296 bytes; one per entry, rewritten by the host when its request changes */
  void*    kv_rows[16];         /* per KV layer: base of the 528-byte rows, indexed by position */
  void*    index_keys[16];      /* per KV layer: base of the 132-byte keys */
  void*    ring;                /* ring_entries × recurrent_bytes */
  uint64_t capacity_tokens;
  uint32_t kv_layers, ring_entries;
  uint64_t recurrent_bytes;
  const uint32_t* page_table;   /* NULL where the slot has an arena: position p is record p. Else record
                                   page_table[p >> 8] << 8 | p & 255 (ADR-017 §4), with --kv-pool */
} SpkSlotView;

typedef struct SpkBatchView {               /* 256 bytes; one per captured batch size B ∈ {1, 2, 4, 8, 16} */
  uint32_t batch_size;          /*   0  B, 1..SPK_MAX_BATCH (16) */
  uint32_t graph_batch;         /*   4  B of the captured graph: 1, 2, 4, 8, 16 */
  uint32_t k_drafts;            /*   8  K of every slot this step; at most 1 when B > SPK_FULL_K_ENTRIES (3) */
  uint32_t flags;               /*  12 */
  uint32_t slot_ids[16];        /*  16  slot of batch entry i; those from batch_size on are padding */
  SpkStepCtl* ctls;             /*  80  SpkStepCtl[SPK_MAX_BATCH] */
  const SpkSlotView* slot_table; /* 88  SpkSlotView[slots], indexed by slot id */
  struct SpkStagingView* staging; /* 96 */
  uint8_t  pad[152];            /* 104 */
} SpkBatchView;

typedef struct SpkStagingView {             /* 64 bytes: the pinned host staging buffer */
  void*    host;                /*   0  pinned host address (SPK_MEM_STAGING, 16 MiB = SPK_STAGING_BYTES) */
  void*    dev;                 /*   8  device alias */
  uint64_t bytes;               /*  16 */
  uint64_t write_seq;           /*  24  device: records written */
  uint64_t read_seq;            /*  32  host: records consumed */
  uint32_t record_bytes;        /*  40 */
  uint32_t records;             /*  44 */
  uint8_t  pad[16];             /*  48 */
} SpkStagingView;
```

Kernels never assume slot 0 or B = 1. As built, a step program takes arrays of control blocks and slot records at
`ctl` and `slot`, an element for each entry, and `entry_rows` in the arguments (§5.4) says which entry a row
belongs to, so the B = 1 fast path is the batched code with one entry, not a second code path. No kernel family
reads `slot_of_row[]` or the batch view: the view belongs to the step-graph glue of `sparkplug_m2.h`, which the
engine does not run ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md)).
Those fields left the ABI version at 1: they occupy what was padding (`pad0`, and for `draft_confidence` the end
of `pad1`). It is 2 since the slot record has `page_table` and is 296 bytes long
([ADR-017](ADRs/ADR-017-shared-paged-kv-pool.md), stage 1). `build.rs` asserts every offset.

**Pinned staging buffer (as designed).** One 16 MiB `SPK_MEM_STAGING` buffer (`cudaHostAlloc`, mapped) is allocated
at start-up. The device appends one fixed-size record per step — emitted token ids, `n_emit`/`n_acc`,
flags, per-slot — and bumps `write_seq`; the host consumes records in order and bumps `read_seq`. The
SSE writer therefore reads emitted tokens from pinned memory without a pageable copy or a stream
synchronisation per slot, and host-sampler logits (16 rows × 262,144 × 4 B = exactly 16 MiB) fit the same
buffer. It is counted in §6. As built the engine has no such buffer: after a program it reads the control blocks of
the entries with `spk_rt_copy`, and the logits too when the host samples. The step-graph glue has one, and the
loader takes memory of this class for residency tier B ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7.3).

### 5.4 Launchers (16)

```c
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
SpkStatus spk_k_eagle3_tap    (SpkRt*, const SpkResidNormArgs*);      /* K02 with SPK_RN_TAP */
SpkStatus spk_k_eagle3_fuse   (SpkRt*, const SpkLinearArgs*);         /* K03 and K04 with SPK_EPI_ADD_ROUNDED_BF16 */
```

Argument structs. `rows` is the row count of the pass; `row_sel` selects which rows a drafter kernel acts
on (`SPK_ROWS_ALL`, or `SPK_ROWS_COMMIT` = the single row `ctl->commit_row`). `entry_rows` = E makes row `r` the
row `r % E` of the window of entry `r / E`, whose control block and slot record are the elements `r / E` of the
arrays at `ctl` and `slot`; 0 means one entry, every row of `*ctl` and `*slot`.

```c
enum { SPK_ROWS_ALL = 0, SPK_ROWS_COMMIT = 1 };

typedef struct SpkEmbedGatherArgs {
  const SpkStepCtl* ctl;  const uint32_t* ids;      /* ids == NULL → ctl->window_ids */
  SpkWeight table;                                   /* EMBED_TOK */
  void* streams;  void* plain;                       /* BF16 [rows,3,d] and/or BF16 [rows,d]; either may be NULL */
  uint32_t rows, d_model;
  uint32_t entry_rows, ids_stride, id_step;          /* ids: bytes from one row's id to the next (0: 4); added r times */
  uint32_t reserved;
} SpkEmbedGatherArgs;

enum { SPK_RN_WRITE = 1, SPK_RN_READ_A = 2, SPK_RN_READ_B = 4, SPK_RN_PLAIN = 8,
       SPK_RN_PAIR = 16,                             /* with PLAIN: the normed plain_in and update side by side in out_a */
       SPK_RN_SUM = 32,                              /* with WRITE: the update is BF16(plain_in + update), plain_in f32 */
       SPK_RN_TAP = 64 };                            /* an EAGLE-3 tap: out_a at a pitch of 3 · d_model */
typedef struct SpkResidNormArgs {
  void* streams;  const void* update;  void* out_a;  void* out_b;   /* BF16 */
  const void* plain_in;                               /* SPK_RN_PLAIN */
  float write_gain[3], retain[3];                     /* 2·σ(write_logit), 1 − 0.1·σ(−retention_logit) */
  float read_a[3], read_b[3];                         /* σ(read_logit) */
  const void* weight_a;  const void* weight_b;        /* BF16 [d] norm weights */
  float eps;  uint32_t ops, rows, d_model;
} SpkResidNormArgs;

enum { SPK_EPI_NONE = 0, SPK_EPI_CLAMPED_RELU2_BF16 = 1, SPK_EPI_ADD_BF16 = 2,
       SPK_EPI_WHT64_HALF = 3, SPK_EPI_F32 = 4, SPK_EPI_HALF = 5,
       SPK_EPI_ADD_ROUNDED_BF16 = 7 };                       /* adds after the projection is rounded to BF16 (EAGLE-3) */
typedef struct SpkLinearArgs {
  SpkWeight w;  const void* x;  void* y;  const void* add;  /* x BF16 [rows,K]; y [rows,N]; add for SPK_EPI_ADD_* */
  const SpkStepCtl* ctl;                                     /* row_sel resolution */
  uint64_t wht_sign_mask;  float clamp;                      /* SPK_EPI_WHT64_HALF; clamped ReLU² scale (16) */
  uint32_t epilogue, rows, row_sel, ksplit, reserved;
} SpkLinearArgs;

typedef struct SpkRouterArgs {
  SpkWeight gate;  const void* bias;                  /* MOE_GATE (decode) ; f32 [512] */
  const void* x;  const void* logits_in;              /* decode: x BF16 [rows,d]; prefill: logits f32 [rows,512] */
  void* logits;  void* ids;  void* weights;  void* groups;   /* f32 [rows,512]; i32 [rows,10]; f32 [rows,10]; Groups */
  SpkStepCtl* ctl;                                     /* active_routes accumulation; row_sel */
  float routed_scale, cum_mass;  uint32_t top_k, min_k, prune, rows, row_sel, group_width;
  uint32_t entry_rows, reserved;                       /* whose active_routes a row counts in */
} SpkRouterArgs;

typedef struct SpkExpertArgs {                        /* K06, K07, K08 */
  SpkWeight experts;                                  /* MOE_EXPERTS: W25Q2, MXFP4 or MXFP4_S2 */
  const void* a;  const void* groups;                 /* latent input [rows,768] (FP16; rotated for W25); Groups */
  void* h;  void* y;  void* out;                      /* FP16 [rows,10,4096]; f32 [rows,10,768]; BF16 [rows,768] */
  const void* latent_norm_weight;  float eps, clamp;
  uint32_t rows, chunk_rows, flags;                   /* flags: bit 0 skip reduce+norm. chunk_rows: h has
                                                       * chunk_rows · top_k slots; 0: one for every route */
  uint32_t top_k;                                     /* routes per row */
} SpkExpertArgs;

enum { SPK_GDP_FACTOR_COMMIT = 1 };                   /* SpkGdpDecodeArgs.flags: lever L3 (CUDA_KERNELS.md K09) */
typedef struct SpkGdpDecodeArgs {
  const void* u;  const void* x;  void* out;          /* BF16 [rows,18432]; BF16 [rows,3072]; BF16 [rows,1536] */
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t ring_offset;                               /* this mixer's offset inside one ring entry */
  uint32_t rows, heads, key_dim, value_dim, householder, flags;
  uint32_t d_model, reserved;
  void* records;                                      /* f32 scratch of the CUDA kernels, 67,968 B a row for NemoChonk-Nano */
  uint32_t entry_rows, reserved2;
} SpkGdpDecodeArgs;

typedef struct SpkGdpPrefillArgs {
  const void* u;  const void* x;  void* out;  void* records;      /* records: scratch [rows,24,708] f32, as in decode */
  const void* decay_beta;  const void* conv;  const void* decay_params;  const void* o_norm_weight;
  const SpkSlotView* slot;  uint64_t ring_offset;  uint32_t ring_in, ring_out;
  const uint64_t* checkpoint_bitmap;  void* checkpoint_out;       /* one 887,808-byte record per set bit */
  uint64_t start_position;
  uint32_t rows, heads, key_dim, value_dim, householder, d_model;
} SpkGdpPrefillArgs;

enum { SPK_DSA_APPEND = 1, SPK_DSA_TOPK = 2,
       SPK_DSA_PACKED_NORMS = 4 };                                /* with APPEND: both norms in one tensor (the drafter's) */
typedef struct SpkDsaIndexArgs {
  const void* qkv;  const void* x;  const void* q_idx;            /* BF16 [rows,4608]; [rows,3072]; [rows,512] */
  SpkWeight wk_wp;  const void* q_norm;  const void* k_norm;
  void* head_w;  void* x_ln;  void* sel;                          /* f32 [rows,4]; BF16 [rows,3072]; i32 [rows,2048] */
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint64_t start_position;                                        /* prefill; with from_ctl, added to ctl->position */
  uint32_t ops, rows, kv_layer, topk, from_ctl, row_sel;
  uint32_t q_heads, head_dim, idx_heads, idx_dim;
  void* scores;  uint32_t scores_stride, scores_rows;             /* f32 scratch of the CUDA kernels */
  uint32_t entry_rows, reserved;
} SpkDsaIndexArgs;

typedef struct SpkSmqaArgs {
  const void* qkv;  const void* sel;  void* out;                  /* out BF16 [rows,4096] */
  const SpkStepCtl* ctl;  const SpkSlotView* slot;
  uint32_t rows, kv_layer, heads, head_dim, topk, row_sel;
  void* parts;  uint32_t parts_floats, entry_rows;                /* parts: f32 scratch for a row's partial sums */
} SpkSmqaArgs;

enum { SPK_HEAD_SCREEN = 1, SPK_HEAD_RESCORE = 2, SPK_HEAD_FULL = 4, SPK_HEAD_ARGMAX = 8,
       SPK_HEAD_DRAW = 16 };                                      /* L1: draw the draft, keep its distribution */
typedef struct SpkHeadArgs {
  SpkWeight head;  SpkWeight q2_codes;  SpkWeight q2_params;  const uint32_t* shortlist;
  const void* x;  void* logits;  void* approx;                    /* BF16 [rows,d]; f32 [rows,V]; f32 [rows,V] */
  uint32_t* cand_ids;  float* cand_logits;  uint32_t* argmax_out;
  SpkStepCtl* ctl;  float margin;
  uint32_t ops, rows, cap, min_rank, row_sel, reserved;
  uint32_t entry_rows, argmax_stride;                             /* bytes from one row's argmax_out to the next (0: 4) */
  uint32_t draft_index;                                           /* L1 only, 0 or the index in window_ids of argmax_out */
} SpkHeadArgs;

enum { SPK_SV_SAMPLE = 1, SPK_SV_VERIFY = 2, SPK_SV_COUPLED = 4 }; /* COUPLED: rows behind a sampled draft */
enum { SPK_SV_KEEP_MAX = 2048 };                                  /* a draw over more tokens is the host's */
typedef struct SpkSampleArgs {
  SpkStepCtl* ctl;  const uint32_t* cand_ids;  const float* cand_logits;  const void* logits;
  uint32_t* sampled;  uint32_t ops, rows, cap, vocab;
  uint32_t ring_entries, entry_rows;                              /* an entry may hold fewer drafts than rows - 1 */
} SpkSampleArgs;

#ifdef __cplusplus
}
#endif
```

**Safety contract.** Every pointer in an argument struct is a device address obtained from
`Backend::alloc`, `Backend::adopt` or a `TensorView`. The program of an architecture (`sparkplug-models`) fills
the structs, and `sparkplug-cuda` (`device.rs`) is the only code that hands them to C. The formats and shapes of the
weights are checked when a model is opened and once more when it is bound (`check_tensors`), and the scratch is sized
for the limits its program runs with. A launcher returns `SPK_E_INVALID` rather than launch with an impossible shape.

---

## 6. Memory on a unified-memory machine

There is one physical pool; the design decides *who owns which pages*, not where bytes are copied.

| Class | What | Size (defaults: 131,072-token context, 8 slots = `--max-concurrency`) | Allocation |
|---|---|---:|---|
| Weights | the `.splug` file | 54,343,503,872 B in the default recipe `mxfp4`, 31,794,925,568 B in `w25-int4-mxfp8` `[TOOL]` | residency tier ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7); tier A/A′: page cache, no private copy |
| KV arenas | per slot: 9 layers × (528 + 132) B × capacity | 778,567,680 B per slot `[TOOL]`; 6,228,541,440 B for 8 | whole at the start on a GPU; on the reference backend pages appear as positions are written |
| GDP checkpoints | 28,409,856 B each | budget 4 GiB → 151 checkpoints `[ESTIMATE: 2³² ÷ 28,409,856]`, and 5 records beside it: four that a prefill pass writes, and the state of the empty prefix | pool of fixed-size records |
| State rings | per slot: 4 entries × 28,409,856 B (K + 2 entries for windows of K > 2 drafts: `--mtp-k`, `--host-drafts`, `--drafter hybrid`) | 113,639,424 B per slot; 909,115,392 B for 8 | once |
| Prefill scratch | W25 936.6 MB + GDP records 556.8 MB + activations | ≈ 2.92 GB `[ESTIMATE: sum of the buffers in hybrid.rs, scratch_plan: those of CUDA_KERNELS.md K07, K10 plus [8192 × 18432] BF16 302 MB, wide residual 151 MB, dense hidden 201 MB, the indexer's scores 134 MB, selection lists 67 MB and smaller ones]` | once |
| Decode scratch, control | for 24 rows at these defaults (8 slots × 3 rows, up to `SPK_STEP_ROWS` = 32 with other settings): logits and the screen's approximate logits, 24 × 262,144 × 4 B each, the attention's partial sums, the drafter's rows, 8 control blocks and slot records; other activations share the prefill scratch | ≈ 79 MB `[ESTIMATE: sum of the buffers in hybrid.rs, scratch_plan]` | once |
| Staging | pinned host buffer (§5.3); as built the engine allocates none | 16,777,216 B | once |

Total ≈ 50.6 GiB of weights (29.6 GiB in `w25-int4-mxfp8`) + ≈ 13.6 GiB of state and scratch `[ESTIMATE: 5.80 + 4.13 + 0.85 + 2.72 + 0.07 GiB]`, against 51.1 GiB of GPU memory
held by the baseline's engine process `[STUDY §4.1]`. At the 524,288-token private maximum a slot's arena is
3,114,270,720 B (2.90 GiB) `[TOOL]`, so a long-context deployment lowers `--slots` (four 524,288-token
slots are 11.6 GiB of arenas); `--max-concurrency` is then capped by the slot count.

Rules:

1. **Everything is allocated at start-up.** The serving path never calls an allocator; a request that
   does not fit the configured context is rejected before it is queued.
2. **Arenas are position-indexed and contiguous.** Position `p` of KV layer `l` is at
   `kv_rows[l] + 528·p`; there is no block table, no paging, no indirection. Rollback is a length.
   With `--kv-pool`, off by default, there is one pool instead of the arenas
   ([ADR-017](ADRs/ADR-017-shared-paged-kv-pool.md)): a slot is a table of pages of 256 positions, and position `p` is
   at `kv_rows[l] + 528·(table[p >> 8]·256 + (p & 255))`. The pool is taken at the start, so rule 1 holds, and
   rollback is still a length. Conversations that have a prefix in common name the same pages; a slot writes only into
   pages it alone names. A request starts when there are pages for its prompt and for 4,096 positions of its answer.
3. **State is device memory in every tier.** Whatever the residency of the weights, state, scratch and control
   are `cudaMalloc` memory (§5.2). `Backend::alloc` hides it: on the reference backend they are heap memory.
4. **Unused weights can be reclaimed by the kernel.** Under tier A′, and under tier A where registration
   does not pin, page-cache pages of the artifact stay evictable; `--mlock` decides whether that is allowed.

---

## 7. Request lifecycle

### 7.1 Engine state machine

```
            open()                 first request admitted            queue empty
 Starting ───────────► Ready ◄──────────────────────────────► Busy
     │                   │  ▲                                   │
     │ fatal             │  └───────────────────────────────────┘
     ▼                   │ shutdown()                           │ shutdown()
  Failed ◄───────────────┴──────────────► Draining ◄────────────┘
  (any fault)                                │ active request done or deadline
                                             ▼
                                          Stopped
```

`/healthz` is 200 only in `Ready` and `Busy`. `Failed` is terminal: the process exits non-zero after
flushing error responses; there is no in-process recovery from a CUDA fault.

A *fault* of the engine is a device error, a panic on the engine thread, or numeric faults that keep coming; a
single numeric fault ends the request whose it is, and the engine goes on (§9.4). The thread has one way out
for all of the engine's: it moves the engine to `Failed`, which no
later transition replaces (a drain included), closes the queue, and gives every request — active,
waiting, or halfway through its admission — its `Failed` event. A thread that ended in any other way
without being asked to leaves the engine `Failed` too, so `/healthz` never reports an engine nobody runs.
`Engine::failed()` resolves at that moment, and `Engine::drain` of a failed engine returns the fault.
`serve` waits for the first and checks the second: it closes the listener, gives the connections 2 s to
flush, writes the flight record and exits with code 9 ([API_AND_CLI.md](API_AND_CLI.md) §1.3), 10 s after
the fault at the latest if the device no longer answers its own teardown.

### 7.2 Request state machine

```
 submit ─► Queued ─► Admitted ─► Restoring ─► Prefilling ─► Decoding ─► Finalizing ─► Done(Stop | Length)
              │                      │             │            │
              │ cancel               └─────────────┴────────────┴── cancel ─► Finalizing ─► Done(Cancelled)
              ▼                                                  any fault ─► Done(Failed) + slot evicted
        Done(Cancelled)                        no token allowed, no memory ─► Done(Rejected)
```

| State | What happens | Leaves when |
|---|---|---|
| `Queued` | waits in the FIFO queue | it reaches the head and fewer than `min(max_concurrency, slots)` requests are active |
| `Admitted` | `Started` not yet sent; step control block and sampler configured; no slot yet | at once, or when a request ahead has read the prefix that both prompts share (§7.3) |
| `Restoring` | `StatePool::acquire_for`: longest-common-prefix match, restore point, GDP checkpoint copied into the ring, the slot's `SpkSlotView` made (its first program writes it) | restore copy enqueued |
| `Prefilling` | eager passes over `[restore point, L − 1)`, `L` the prompt's length, a segment in each tick whose pass has room for it, of ≤ 8,192 rows, or ≤ 1,024 while others decode (§7.3); none when the restore point is `L − 1`; a checkpoint at `L − 1`; then the first decode step, a window of one row holding the prompt's last token, which samples the first token | the first token is emitted (`Started`, then the first `Tokens`) |
| `Decoding` | one decode step per tick, batched with the other decoding requests (§9) | stop token, `max_new_tokens`, context full, cancellation, or a constraint that allows no token (the request fails, its slot keeps the text) |
| `Finalizing` | commit, store the turn checkpoint, `StatePool::release` | done |

**Invariants** (each has a test at seam S1):

- **I1** At most `min(max_concurrency, slots)` requests are between `Admitted` and `Finalizing`, and no
  two of them hold the same slot (slot leases are exclusive).
- **I2** Requests are admitted in arrival order; a cancelled queued request never runs.
- **I3** After every step, slot state reflects exactly the emitted tokens: no speculative state survives
  a step other than stale KV rows beyond `context_len`, which are unreachable by construction.
- **I4** After `Finalizing`: token history length = `context_len`, and a GDP checkpoint exists at
  `floor64(context_len)` unless `context_len < 64`.
- **I5** A cancelled request leaves its slot valid at its last commit.
- **I6** KV rows and indexer keys at positions `< context_len` are never rewritten.
- **I7** A GDP checkpoint at position `P` equals the GDP state after exactly tokens `[0, P)` of the
  slot's token history.
- **I8** The token emitted at a position depends only on the prompt, the sampling parameters and the
  seed — not on K, not on which drafts were accepted (at temperature 0 this holds up to the documented
  numerical tolerance between the screen and full head; with a seed it holds for the sampler by the
  counter-based generator). `--draft-rule residual` gives I8 up for the requests it applies to, at a
  temperature above 0: the distribution of their text is the one of K = 0, the tokens of a seed are not
  ([V2_SPEC_TREE.md](V2_SPEC_TREE.md) §5.3). It is off unless asked for.
  **It does not depend on the other requests either**, those it decodes with or those that share its prefill passes: the
  rows of a prefill have the same bits however the prompt is cut into passes and whatever else is in them
  ([CUDA_KERNELS.md](CUDA_KERNELS.md) §1.4). What stays is a tolerance between the two kinds of pass: a position that a
  decode step computed, and that a later prompt finds in the cache, agrees with the prefill of that position to the
  kernels' parity bound, not to the bit.
  **With `--prefill-fp8` this is a statement about one configuration, not across the switch.** The switch
  changes the state a prefill pass leaves (FP8 activations for the classes named, [CUDA_KERNELS.md](CUDA_KERNELS.md)
  K04), so the tokens of a prompt may differ from those without it, and a position that a prefill pass computed
  is not bit for bit the position a decode step would have computed. Within one setting of the switch the
  invariant stands as written: K and the drafts still change nothing.

### 7.3 Admission and the batch tick

Up to `max_concurrency` (default 8, 1..16) requests are active at once, each on its own leased slot, and
`queue_capacity` (default 8) more may wait. Beyond that `submit` returns `Rejected::QueueFull` (HTTP 429
with `Retry-After`). The engine thread admits requests between two ticks, and a tick can take seconds, so
the bound is on both numbers together:

    active + queued ≤ min(max_concurrency, slots) + queue_capacity

A request that a free slot is there for is therefore never refused because the engine has not got round to
it. A slot is given back before the last event of its request goes out, so as many clients as the right
side says, each with one request at a time, never see a 429.

Each tick has at most one prefill pass followed by one decode step for every decoding request,
including those whose prompts ended in this tick. The requests that have waited longest decode
in the first program (§9).

The first segment alternates between the oldest request and the one with the fewest rows left.
The hybrid and plain dense GQA programs fill the remaining rows with the shortest ready prompts
first. A prompt can span ticks. The whole pass shares `max_prefill_rows` (8,192 by default), further
limited to `interleaved_prefill_rows` (1,024 by default) while any stream decodes. A segment stops
at a prefix another request needs: a request whose prompt shares at least 192 tokens with one that is
still being read, beyond what is cached for it, takes its slot only when that prefix is there
(`engine/prefix.rs`). If the checkpoints of a segment cannot fit in the remaining staging records,
the scheduler defers that segment to a later tick.

A large part of what a pass costs does not depend on its rows: every block's weights are read once per pass. With
`layered_prefill_rows` (`--layered-prefill-rows`, off by default), a pass beside streams may therefore have that many
rows instead. It is cut between blocks of the trunk into as many parts as there would be passes of
`interleaved_prefill_rows`, one part runs per tick, and the streams have their step after each. The rows go through the
same launches, so no bit of an answer depends on it. What a step program writes over in the scratch (the first
`SPK_STEP_ROWS` rows of the residual streams, of the update that waits for the next block and of the drafter's taps) is
copied behind the rows of a step in `fin` at a cut, and back before the next part. The rows of a pass count, and its
checkpoints exist, when the last part has run. Until then its requests keep their slots, also one whose client has left. If the
last stream ends meanwhile, the rest of the pass runs at once. The image encoder has no turn between two parts, so no
pass is cut while it has a picture or a prompt still needs one. Beside an encoder, a request whose client leaves before
the last part has no step after it. An engine whose passes have less than eight times the rows of a step does not cut
them.

The pass shares projections and expert launches. Each segment has a separate slot record and
absolute position range for attention, rotary embeddings and KV writes. Recurrent scans use the
segment's own ring entries and bitmap and write disjoint checkpoint records. After one sync, the
engine commits each segment to its lease. The final prompt token stays in its own first decode
window. Statistics count the pass once and each request records its own range of rows.

A client that disconnects while queued is removed; one that disconnects while active is cancelled at the
next tick and its slot released, whether or not it had a turn (behind the last part of a pass that is cut, if that
one reads its prompt).

The table has the drafts of `--k-policy fixed` at `--mtp-k 2`. The default of `serve`, `auto`, prices them
program by program, from none up to `--mtp-k` (§9.1); for text of average acceptance it comes to the same numbers.

| Decoding requests B | Graph | Drafts a slot | Note |
|---:|---|---:|---|
| 1 | B = 1 full-step graph | 2 | the fast path; identical to the single-user engine |
| 2–3 | one of B entries | 2 | 6 or 9 rows |
| 4–8 | one of B entries | 1 | 8 to 16 rows; the second draft stops paying at 4 (ADR-003) |
| 9–16 | one of B entries | 1 | 18 to 32 rows in one program |

Slots share a program when they need the same one: with the drafter or without, and room for a window
(`StepClass`). Who samples them need not be the same. Where the host samples some of them (§9.3), the others can
share its program, with the full head: the host draws the tokens for them that K14 would. That costs the rest of the
head and the host's time for every row, and saves a pass over the weights, so the planner compares the two
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth)): one request with `logprobs` beside seven others
takes 42 ms a round at K = 1 instead of 54 `[ESTIMATE: the built-in step costs]`. Slots of one kind have the programs
they would have without the other. Behind a screen that is not exact (§9.3) the kinds stay apart: the full head finds
tokens that such a screen misses, and what a request says would depend on who else is there.

---

## 8. Hybrid state and the prefix cache

### 8.1 What a slot holds

| Part | Per | Size |
|---|---|---:|
| KV rows | position × 9 KV layers | 528 B |
| Indexer keys | position × 9 KV layers | 132 B |
| Token history | position | 4 B |
| GDP checkpoints | retained positions | 28,409,856 B each |

KV rows are *positional*: the rows of a prefix are valid for any continuation of that prefix. GDP state is
*cumulative*: it is valid at exactly one position. A prefix can therefore be resumed only at a position
where a GDP checkpoint exists. That asymmetry is the whole design problem, and the reason the baseline's
hits land on 1,344-token blocks `[STUDY §4.3]`.

### 8.2 The checkpoint grid and retention

GDP checkpoints exist at multiples of **64 tokens** (the grid on which the baseline's GDP prefill
already emits `[STUDY §4.3]`), and one per request at its prompt's last token. Keeping every grid checkpoint would cost 28,409,856 ÷ 64 = 443,904 B per
token — 75 times the KV arena's 5,940 B per token — so retention is sparse and policy-driven:

| Kind | Where | Kept | Purpose |
|---|---|---|---|
| **Tail** | the two most recent grid positions reached, in prefill or in decode | while the slot lives | continue the same conversation: the next turn's prompt extends this response |
| **Turn** | `L − 1`, `floor64(prompt end)` and `floor64(response end)` of each request, `L` its prompt's length | last `turn_keep` (8) turns per slot | regenerate (`L − 1`: the repeat starts with a decode step, no prefill pass), edit the last message |
| **Branch** | `floor64` of the point where a prompt parts from a cached history that goes on another way | as the request's turn checkpoints, of which it is one, but it outlives the anchors | the next prompt that begins the same way |
| **Anchor** | every `anchor_interval` (4,096) tokens | within budget | deep rewind without recomputing from 0 |

All checkpoints share one byte budget (`checkpoint_budget`, default 4 GiB). Slot by slot from the least
recently used, eviction takes the plain turn checkpoints, oldest first; then the anchors, coarsest spacing
last; then the branch checkpoints, oldest first. The deepest checkpoint before the end of a slot's last prompt
goes after all of these, whatever its kind: a prompt that begins like that one and ends in another way can resume
from nothing nearer. That one and all after it are what the next turn goes on from, and no conversation gives them up
while another one still has a checkpoint before its own to spare; only what a request called `low` goes before that.
So the anchors of a long prompt do not cost the other conversations their place, also where there are far more of them
than slots (`--kv-pool`). The tails go only with the slot. Slots themselves are evicted least recently used when a
new slot is needed. A request can change that order for a time after it has ended (`CacheRetention`, API_AND_CLI.md
§6.1): what it calls `low` goes before everything else, what it asks to keep goes after what nobody asked to keep.
The hint changes the order only, for slots, checkpoints and the RAM tier alike, and no request ever waits for it to
run out. Of a slot's checkpoints it keeps those the next turn goes on from; the others go as if there were no hint. And unless its priority is `high`, it does
not outlast a conversation that came back to find its slot given up and is at work again: one that had a request within
the last minute.
For a 131,072-token conversation, 32 anchors are 0.91 GB `[ESTIMATE: 32 × 28,409,856 B]`.

A request still in the queue has no claim on a slot. The engine can lease a slot to a cold prompt
before it looks up the next prompt in the same admission loop (§7.3). If that slot held the only copy
of the next prompt and the pool discards it, the repeat can itself start cold and displace another
conversation.

Looking ahead for exact repeats alone can increase the number of rows read. Consider a pool with
private KV and no other copies. All slots are idle and hold unrelated prompts of equal priority.
The least recently used slot holds a short prompt and the next oldest a long one. A cold request
arrives, followed by a continuation of the long prompt and a repeat of the short one. LRU keeps
the long prefix for the continuation. Evicting it to protect the repeat saves only the short prefix.

How checkpoints are produced:

- **In prefill**, `gdp_prefill_scan` writes the positions `StatePool::wanted_checkpoints` asks for
  (K10).
- **In decode**, when the window of a step contains a grid position `P`, the ring entry of the row at
  position `P − 1` *is* the state after `[0, P)`. If that row is accepted, the engine enqueues one
  `Backend::copy` of that ring entry into the checkpoint pool after the step:
  28.4 MB read and written once per 64 tokens, 0.25 ms at 225 GB/s `[ESTIMATE: 2 × 28,409,856 B ÷ 225 GB/s]`
  against the ≈ 580 ms those 64 tokens take at 110 tok/s.

### 8.3 Matching and restore

On `acquire(prompt)`:

1. For each slot, `H` = length of the common prefix of `prompt` and the slot's token history. One
   walk through the prefix tree finds it for all of them: a node is a KV strip of 64 tokens, shared by
   every slot whose history begins with the same tokens (§8.5).
2. Choose the slot with the largest restore point (step 3). If there is none, take a free or
   least-recently-used slot and start cold (`restore point = 0`).
3. **Restore point** `R` = the largest checkpoint position `≤ min(H, prompt.len − 1)`. At least one
   prompt token is always recomputed, because the last prompt token's logits are needed. For a request that
   drafts, `R` also stays within the part that has the drafter's KV rows: a request at K = 0 writes none. Nor
   does such a request resume at the very position where a slot's conversation parts from the prompt, but at the
   checkpoint before: the drafter's row there was made with the other's next token (`engine/prefix.rs`).
4. **In place or fork.** If the best slot is leased by another active request, its prefix is always
   *forked* into a free slot (KV rows `[0, R)` plus the checkpoint at `R`), never shared in place — the
   64-token prefix cache is shared across slots without aliasing mutable state. Otherwise the slot is reused in
   place (`context_len ← R`, later checkpoints dropped) if the prompt continues its conversation: it contains the
   conversation's first prompt, and `H ≥ fork_threshold × slot.len` (default 0.5). So is the slot that a cold start
   would evict anyway. Otherwise the request gets the least recently used idle slot and the shared
   prefix is copied into it — `R × 5,940` B of arena plus one checkpoint — so that two conversations
   sharing only a system prompt do not destroy each other's state. With `--kv-pool` nothing is copied but the
   checkpoint and the page that `R` lies in, 1.5 MB at most; and the conversation that the slot had stays in the
   pool, without a slot, until its pages are needed.
5. Copy the checkpoint at `R` into ring entry `ring_base`; write the slot's `SpkSlotView` record.
6. Prefill `[R, prompt.len − 1)`: the **tail recompute**, at most 63 tokens plus whatever is genuinely new.
   The prompt's last token is the input of the first decode step (§7.3).

`cached_tokens = R` is reported in `Started` and in `usage.prompt_tokens_details.cached_tokens`. Telemetry
classifies every lookup as `miss` (`R = 0`), `repeat` (the prompt is entirely a prefix of the slot's
history) or `continuation` (the prompt extends it), counts exact cached and prompt tokens, and keeps TTFT
histograms per class — Spark A Track 1 measured the 64-token sub-block reuse at −36 % repeat TTFT
(369 → 234 ms), which is the number these series are built to re-check.

Compared with the baseline: its warm requests recompute `prompt_length mod 1,344` tokens, 672 on average
and 257 for the bench's 5,633-token prompt `[STUDY §4.3]`; sparkplug recomputes `prompt_length mod 64`
plus new tokens — 1 token for that prompt (5,633 = 88 × 64 + 1).

### 8.4 Slots under concurrency

A slot is self-contained: its KV arena (or its pages of the pool), indexer keys, **its own GDP state ring** and
its token history, addressed through its `SpkSlotView`. Leases are exclusive (I1); `acquire` prefers the best-matching
unleased slot, forks from a leased one, and otherwise takes the least-recently-used unleased slot. With
all slots leased, or with `--kv-pool` too few pages free, admission waits — the FIFO is the back-pressure.
Step graphs are captured per batch size; the control blocks and slot records in control memory, not the graph, name the slots
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md), revised).

### 8.5 Beyond the slots: the RAM tier and the SSD

A slot holds one conversation. What it loses when another takes it, or when an edit rewinds it, can go
on to two further places. Both are off by default, and neither is known to a step or a prefill pass.

- **The RAM tier** (`--ram-tier`, [ADR-006](ADRs/ADR-006-64-token-hybrid-kv-gdp-prefix-cache.md)) hangs
  what the slots lose into the prefix tree of §8.3: a KV strip once, however many conversations share it,
  and the GDP checkpoints that end them. Everything lives in frames of one strip, taken at start-up; a GDP
  checkpoint takes 75 of them. When there is no room, the restore point goes that saves the fewest tokens for
  its bytes, and a newcomer that is itself the cheapest is not taken in. `acquire` resumes from the tier
  where it reaches deeper than every slot. All copying takes place in `acquire`.
- **The SSD prefix cache** (`--ssd-cache`, [ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)) survives the process.
  `acquire` reads from it what neither slots nor RAM tier have. It is written in `StatePool::maintain`, a
  bounded unit of work at a time, which the engine calls while no request is active and the queue is
  empty, and at a shutdown until all is saved or the deadline has come.

**Only whole states are copied out of a slot**: KV rows of committed positions, and a GDP state that is
stored in full. That is the ring entry of a grid position, and the one with which a prefill or a restore
ends. After a draft row, a kernel may leave only the factors of its update in the ring
(`SPK_GDP_FACTOR_COMMIT`).

---

## 9. The decode step: eager (M1) and graph (M2)

### 9.1 Positions and what a step does

Let row 0 be the last emitted token `x`, at position `p`; its KV rows have not been written yet. Rows
1…K are the drafts `d_1 … d_K` at positions `p+1 … p+K`.

```
1  K01  embed the window
2  trunk: 40 blocks over M = 1 + K rows   (KV rows and indexer keys written at p … p+K; GDP ring entries written)
3  K02 readout → K13 head → logits or candidates for all M rows
4  K14 sample y_0 … y_K ; verify: n_acc = leading matches of y_r == d_{r+1}
       emit y_0 … y_{n_acc} ; commit_row = n_acc ; context_len = p + n_acc + 1 ; ring_base ← entry of row n_acc
       position ← p + n_acc + 1 ; window_ids[0] ← y_{n_acc}
5  drafter, K times: MTP block (attention over the window in the first pass, FFN on the commit row only),
       draft head, argmax → next_drafts → window_ids[1…K]
```

Rows `0 … n_acc` were computed with correct inputs, so their KV rows (positions `p … p+n_acc`) and the
GDP state after row `n_acc` are final. Rows beyond are simply not referenced again: **rollback is the
assignment of two integers** (`context_len`, `ring_base`). Stale KV rows are overwritten when their
positions are computed for real (I3, I6).

**As built (M2, reference backend).** Step 5 is interleaved with step 4, because K11 addresses its rows
from `ctl->position` and verification moves it:

```
4a K14 sample y_0 … y_K
5a drafter over the window: row r pairs the final hidden vector of row r with the embedding of y_r,
       and writes the MTP block's KV row at p + r; attention for all rows when drafts are wanted
4b K14 verify (as above)
5b the commit row's two vectors gathered (K01); FFN, draft head, argmax → window_ids[1]
5c for each further draft j: one row at position + j − 1, pairing the previous pass's output with the
       embedding of window_ids[j] → window_ids[1 + j]
```

Drafts go straight into `window_ids`; `next_drafts` is unused. A step that wants no drafts but belongs to
a request that speculates runs 5a without attention, so that the MTP block's KV rows cover the whole
context (`Drafter::Track`). The launch list, and what in it is an assumption about the baseline, is in
[M2_CPU_NOTES.md](M2_CPU_NOTES.md) §2.2 and §4.

With `--k-policy auto` and no request-level K, the screened draft head also writes
`draft_confidence[j]` for `window_ids[1 + j]`. For exact candidate logits `z`, the winning
probability is `1 / sum(exp(z - max(z)))`. This estimates confidence within the screened set
and can overstate acceptance when the screen misses a competitor. K14 clears all seven scores
at verification. An empty or non-finite row leaves zero, the same as an unscreened draft.

The planner multiplies the conditional scores along a prefix to price its verification rows.
Until the request has observed its first MTP draft, a first-position score below the acceptance
prior is priced at the harmonic mean of the two. This gives a marginal draft a chance to run
while keeping the estimate below twice the score, so very low scores can still yield K = 0.
Later positions and subsequent windows use the scores directly.
For the cost of making drafts for the following window, it averages each score with the historical
acceptance at that depth before multiplying. Missing scores use historical acceptance alone.
Fixed K and requests that name K ignore scores. Only actual token matches update acceptance.

The drafter follows the baseline `[STUDY §3.1; WT:…/nvidia/mtp.py:195-224, 315-361]`: input
`eagle_linear(concat(norm_e(embedding), norm_h(trunk hidden)))`; one block (`input_layernorm` → sparse
MQA → `post_attention_layernorm` on `attention + residual` → latent MoE whose routed input is
`shortcut_norm(residual)`, unpruned top-10, MXFP4 experts) → final norm → draft head over the shortlist →
greedy argmax. The exact pairing of embeddings and hidden states per row in the first pass is defined by
the baseline's `target_dependent_ar/speculator.py:339-389` and is transcribed, not redesigned, in M2;
parity test P-12 pins it. The program that exists was written from this description, without the
baseline's source: until P-12 runs, the pairing is an `[ASSUMPTION]`
([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §4, item 3).

### 9.2 M1 — exact decode

`StepShape { k: 0, head: Full, part: Whole }`, **eager mode**: the engine thread calls
`BoundArch::emit_step` on the `CudaBackend`, which launches each kernel directly, then `sync`, then reads
the step control block. Sampling is `GraphSampler` in greedy mode or `HostSampler`. No drafts, no screen,
no graph. This is the configuration in which kernel parity, model parity and state invariants are
established, because every intermediate buffer can be read back between launches and compared with the
reference backend (`--backend shadow`, `bench --suite parity`).

### 9.3 M2 — the step graph

**Capture.** For each `StepShape` in use the engine calls `begin_graph`, the *same* `emit_step`, and
`end_graph`. Capture is legal because every launcher obeys the rules of
[CUDA_KERNELS.md](CUDA_KERNELS.md) §1.2: all pointers are engine-lifetime constants (scratch, ring, step
control block, slot records, batch views, staging buffer, weights), and everything that changes between steps or requests is
*data* behind those pointers.

| Graph | Shape | Captured |
|---|---|---|
| default | `B = 1, k = 2, Screen, Whole` — the full-step fast path | at start-up (inside the cold-start budget) |
| MTP verification, per draft length L | `B = 1, L = 0, 1, 2` (verify `1 + L` rows, extending the K = 2 full-step graph) | at start-up |
| batched | `B = 2, k = 2` and `B = 4, 8, k = 0, Screen, Whole` | at start-up with `--max-concurrency > 1` |
| fewer drafts | `k = 0 / 1, Screen, Whole` at B = 1 | on first use, or at start-up with `--precapture all` |
| host sampler | `k = 0…2, Full, TargetOnly` + `DraftOnly` | on first use (host-sampler requests) |

**As built (M2).** The engine keeps one graph per step program it has run, in a map on the engine
thread (`Runner::run_step`). A program is captured the **first time it runs**, not at start-up: `begin_graph`,
the same `emit_step`, `end_graph`, then the replay of the new graph as that step. Nothing is captured before
the first request, so the cold start pays nothing; the first step of a program with the trunk is 3 to 5 ms
longer, one of a program without it under 0.5 ms `[MEASURED: GB10, 1 to 8 streams, medians]`. The table above
is therefore, for now, "on first use" in every row, and `--precapture all` means the same as `default`. The
shapes are those of the table plus what the host-sampler and redo paths need (`TargetOnly`, `DraftOnly`,
`HeadOnly`), each per `k` and, where its part reads it, per state of the drafter — 23 graphs over the
generations of the device test. `--precapture none` launches every step kernel by kernel, as M1 did. A backend that cannot capture runs launch by launch without a warning, because it is
asked to on purpose: the shadow backend (it compares after every launch), the profiling backend of
`bench --suite kernels` (it synchronises after every launch) and a test backend with hooks installed. A
capture that fails for any other reason degrades that shape the same way; there is no fatal start-up
capture and no `--allow-eager`. `EngineStats::step_graphs`, `graph_capture_us` and `graph_programs` count
the graphs captured, the time their captures took and the step programs that were replays; `bench --suite
decode` prints them.

**Shapes that share a graph.** A part of a step does not read every field of its shape, so several shapes can have the
same program. The key of the map is `StepShape::program`, the shape with one value for what its part does not read:

| Part | Entries, k | Head | Drafter |
|---|---|---|---|
| `Whole` | in the key | in the key | in the key |
| `TargetOnly`, the trunk and the head | in the key | in the key | off or not: a fused drafter takes taps from the trunk |
| `HeadOnly`, the head behind a screen that overflowed | in the key | in the key | left out |
| `DraftOnly`, what follows the host's samples | in the key | left out: the tokens are there | in the key |

Everything else goes by the shape as before: the step costs, the plan, the telemetry. A field that a part comes to read
has to go into the key, or two programs would share the graph of the first. `sparkplug-models`, tests/step_graphs.rs,
records the programs of all shapes, and compares those of every two that differ in one field.

**How many there can be.** A graph is kept until the engine ends; nothing evicts one. Their number is bounded by the
number of programs. A shape is the entries B (1 to `--max-concurrency`), the drafts k of a window (0 to K, with
B × (1 + k) ≤ 32 rows), the head, the part, and what the drafter does (off, track, or 1 to K drafts). Prefill passes and
the image encoder are launched kernel by kernel, so prompt lengths and pictures add none; neither do positions, slots,
sampling parameters or constraints, which are data. With the defaults of `serve` (8 slots, K = 2) that makes 288 programs at
most, 192 of them with the trunk; with 16 slots and K = 7 it is 1,359, 899 of them with the trunk. A graph with the
trunk takes about 7 MiB of host memory and one without it under 1 MiB `[MEASURED: recipe mxfp4, --max-concurrency 8]`, so
the bound is 1.4 GiB with the defaults and 6.4 GiB with the largest flags `[ESTIMATE: 7.0 and 0.6 MiB a graph]`. Five
minutes of mixed requests against the fixture model ran 326 shapes with the defaults, which have 203 programs, and 635
with 16 slots, K = 7 and drafts of every kind, which have 451 `[MEASURED-CPU: 6,107 and 6,202 requests]`.
`EngineStats::step_graph_host_bytes` is what they take, by what the process
grew while each was captured (`sparkplug_step_graph_host_bytes`): 641 MiB for 213 graphs of the default recipe, whose
server held 636 MiB more than one with `--precapture none` after the same requests `[MEASURED: GB10, 1 to 8 streams]`.
That was with a graph for each shape. For another set of requests such a server captured 272 and, in a second run, 266 graphs
of 832 and 815 MiB, and one that shares them 185 of 639 MiB `[MEASURED: GB10, 1 to 8 streams]`.

**Per-batch-size graphs.** `StepShape::entries` is part of the shape, so every number of decoding slots
from 1 to 16 that share a program has its own graphs, captured on first use. A program of B entries
runs one launch list over B windows without padding. At 16 streams with one draft each, the dense
layers serve all 32 rows in one pass over their weights. The draft screen takes up to eight streams
in a launch ([CUDA_KERNELS.md](CUDA_KERNELS.md) K13). The planner can still split by step class, cost,
`--step-batch` (default 16) or backend row capacity. Control blocks and slot records live in control
memory, so one graph serves any set of slots. With `--k-policy fixed` a program over up to three entries
(`--mtp-full-batch`) makes the K of its requests and a larger one makes one draft. The default of `serve` prices
the drafts of every program (§9.1), which for text of average acceptance comes to the same
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)).

**Longer windows.** A window has up to eight rows, what `SpkStepCtl` holds. `WindowLimits` ties the drafts to
the state ring: row r writes ring entry `ring_base + 1 + r`, and the entry at `ring_base` has to outlive the
window, so K drafts need K + 2 entries. The engine's K is the smallest of three limits: the architecture's
`max_k`, the rows the backend computes with the bits they have alone (`Backend::max_window_rows`: 8 on the
GB10 and on the reference backend), and what a program of B entries has rows for (`drafts_for_rows`).

**The scaffold of `step_graph`.** The next paragraph and the graph sizes 1, 2, 4, 8 and 16 with padding entries
describe `sparkplug-cuda/src/step_graph` ([M2_STEPGRAPH_NOTES.md](M2_STEPGRAPH_NOTES.md)), a table of graphs
that needs no host write between steps. The engine does not run it.

**MTP verification per draft length.** The drafter's proposed length L ≤ K varies per step (a draft is cut
when its probability falls under the threshold). Instead of always verifying K rows, one verification
graph per L is captured as a continuation of the full-step K = 2 graph; the step launches the graph for
the L just produced, so a step with a short draft does not pay for verify rows it will not use.

**Replay.** The step loop of the engine thread for one request, without what §7.3 and a host sampler add:

```rust
loop {
    backend.run_graph(graph)?;                 // cudaGraphLaunch
    backend.sync()?;                           // cudaStreamSynchronize
    let out = ctl.read_out();                  // as built a copy, `spk_rt_copy` (§5.2)
    if out.flags & NUMERIC_FAULT != 0 { return fail_this_request(); }      // §9.4: the others go on
    if out.flags & SCREEN_OVERFLOW != 0 { redo_head_full(&mut out)?; }      // rare; counted
    pool.commit(&mut lease, &out.emit_ids[..out.n_emit], out.context_len);
    maybe_store_checkpoint(&out)?;             // §8.2, when a grid position was crossed and accepted
    events.send(Tokens { ids: out.emitted() })?;                            // error ⇒ client gone ⇒ cancel
    if out.flags & STOP_HIT != 0 || budget_exhausted() { break; }
}
```

The device advances `position`, `window_ids`, `context_len` and `ring_base` itself, so the host writes
nothing between steps, unless the next window has another K or drafts that the host wrote. That makes a later
optimisation possible without changing any kernel: launching step *n+1* before reading step *n*'s output and
discarding it if step *n* stopped (`prev_position`/`prev_ring_base` exist so that a discarded step can be undone by
restoring two integers). It is not part of the M2 gate.

**Host-sampler steps** run as two graphs with the host in between: `TargetOnly` (through the head,
`HeadMode::Full`), then `HostSampler::sample` and verification on the CPU writing the same control-block
fields `verify_commit` would, then `DraftOnly`. As built (M2, reference backend): with a drafter the host
writes its samples to `ProgramOutputs::sampled` and K14 verifies them inside `DraftOnly`, after the
drafter's pass over the window (§9.1); without one the host verifies and there is no second part. A step
whose screen overflowed, or whose audit disagreed, is finished the same way after `HeadOnly`. Such a step may have
entries that K14 could sample (§7.3). The host draws for them with K14's definition of a sample, from the same seed
and position, so the tokens are the same and there is no state to hand over: the next step may be K14's again.

What the host finds for an entry depends on that entry alone. So the engine thread and up to three workers draw the
entries of such a step side by side (`engine/workers.rs`), and find the tokens, log-probabilities and counts that one
thread finds in turn. An entry that is alone stays with the engine thread, and the workers end with the engine.

A worker runs wherever the engine thread may, on a GB10 also on the slower cores, where the log-probabilities of a token
take 1.7 ms instead of 0.6. The engine thread therefore keeps every entry that a worker three times as slow would have
done later than the engine thread alone would have all of them: of two slots with log-probabilities both, of three one.
For eight of them the host needs 1.5 ms instead of 5.1 with the workers on the faster cores and 3.9 on the slower ones,
and for one beside seven that K14 could sample 0.7 instead of 0.9 on either. Three of them are the closest call: 0.9 ms
instead of 1.9 on the faster cores, and 2.1 on the slower ones `[MEASURED-CPU: K = 0, 262,144 made-up logits a row]`.

**Exactness.** Verification accepts a draft only if the token sampled from the trunk's own distribution
at that position equals it ([CUDA_KERNELS.md](CUDA_KERNELS.md) K14), so MTP changes speed, never the
distribution. With the Q2 screen the distribution is that of the exact INT4-g32 logits restricted to the
candidates; the restriction is exact for greedy decoding whenever the true argmax is a candidate, and for
sampling with `min_p ≥ 0.005` because a token more than `ln(1/0.005) = 5.3` logits below the maximum is
excluded by `min_p` itself, well inside the screen's margin of 10 once the screen's own error is accounted
for by that margin. `--head-audit` measures how often the screen would have changed an emitted token.
As built, an audited step that disagrees is also finished from the full logits, and "sampling" above means
the definition of `sampler::sample_candidates`, in which `top_p` is measured over what `min_p` and `top_k`
keep — the definition under which the restriction is exact bit for bit
([M2_CPU_NOTES.md](M2_CPU_NOTES.md) §4, items 6 and 7).

### 9.4 Faults

**A device fault is the engine's.** Any non-zero `SpkStatus` fails every active request with
`EngineError::Device`, evicts their slots, and moves the engine to `Failed` (§7.1). Such an error names no
entry, and what it leaves in the memory of the device is anybody's guess.

**A numeric fault is its request's.** A kernel that sees a non-finite value in logits or state raises
`NUMERIC_FAULT` in the control block of the entry it belongs to. The entries of a program share neither rows
nor state, so what it computed for the others is what they would have had without this one. The engine ends the
request with `EngineError::Numeric` and goes on:

- **Nothing of the window is said or kept.** No request — the one-token warm-up of `serve --warmup` among
  them — is given a token sampled from logits that are not numbers. A prefill pass has no head: what went wrong
  there shows in the request's first step, before its first token. The flag stays up when another program runs
  over the same window (the full head after a screen, the drafts made behind a step), and the host raises it
  too, for logits that it reads to sample from them, to audit the screen or to make up for it.
- **Nothing of the slot is used again.** It is released as `Faulted`: history, KV rows, state ring and
  checkpoints go. Nobody knows in which row it began, so whatever was copied out of the slot while the request
  ran goes too: the slots that began with a copy of its rows, and the RAM tier, whole, if any of them got there.
  A request that runs on such a copy keeps its slot, because its own logits say whether it is sound. But nobody
  else resumes from it, it is cleared when that request ends, and it is never written to the SSD. What the
  faulted request had resumed from itself stays where it is.
- **The known answers are asked for at once.** The engine cannot know whether it was the prompt or the device.
  `Engine::numeric_faults` tells of every such end, and `serve` then makes a self-check with all its prompts
  together, beside the requests that go on (`Guard::check_after_faults`). One wrong answer, or one that ends in a
  numeric fault itself, ends the server with exit code 9. A server that drains does this before it stops its
  engine. Without known answers (`--self-check`) only the next rule holds.
- **Faults that keep coming are the engine's.** Three are forgiven within 5 minutes. With the fourth the engine is
  `Failed`, as after a device fault, whatever the self-checks said: they do not see a fault that spares their
  prompts. What goes wrong once can hit several requests, all that run or all that have read the same document;
  so a fault counts only if its request was admitted after the last one that counted. The limit lets a client
  try a bad prompt again, which most do twice by themselves, and is the time in which systemd counts restarts.

**A failed capture** (`SPK_E_CAPTURE`) for a non-default graph degrades that shape to eager mode and logs a
warning. As built (§9.3), the default graph is no exception: starting does not depend on a capture, no
warning is logged, and there is no `--allow-eager`.

---

## 10. Observability

Telemetry is **on by default** from M0 ([ADR-007](ADRs/ADR-007-telemetry.md)); `--no-telemetry` turns
the recording off (the `/metrics` endpoint stays, reporting `sparkplug_telemetry_enabled 0`).

- **Host records (M0).** The engine thread writes fixed-bucket atomic histograms and counters and pushes
  64-byte µs spans into a lock-free seqlock ring (16,384 entries, overwrite-oldest, lost spans counted).
  Per request: queue wait, prefix-cache lookup class and exact cached tokens, restore, each prefill chunk,
  TTFT by cache class (`miss`, `repeat`, `continuation`), ITL and TPOT with exact p50/p95/p99, MTP drafted
  and accepted per position (0 … 6), `mean_a`, head rescore candidates, the **mode tag**
  (`lossless_k0`, `speculative`, `lossy`). Per step: decode wall time, the batch shape (B, graph B, K,
  rows, `n_emit`, `n_acc`) and who proposed its drafts. State: KV bytes used/reserved, ring and checkpoint
  bytes, leased slots, and the machine's memory from `/proc/meminfo` (total, available, page cache, dirty,
  anonymous, committed, swap used).
  Overhead budget < 0.5 % of a decode step; measured per record in the unit tests.
- **Prometheus (M0).** `/metrics` exports all of the above with sub-millisecond buckets (100 µs resolution
  below 1 ms), step times and acceptance also by decoding slots, K and draft source. Series names are in
  [API_AND_CLI.md](API_AND_CLI.md) §6.8, a Grafana dashboard and alert rules in
  [deploy/observability](../deploy/observability/README.md).
- **Flight recorder (M0).** `--trace-out FILE.jsonl` on `run`, `serve` and `bench` streams every span and a
  per-request record as JSON lines from a separate thread. It
  is the instrument for decomposing the **step residual** `[STUDY §5, open questions]`.
- **Client side (M0).** `sparkplug bench` measures the SSE/event inter-arrival gap p50/p95/p99/max as the
  client sees it, next to the engine's ITL, so transport stalls (Nagle, buffering) are visible; the server
  sets `TCP_NODELAY` on every accepted socket by default.
- **OTLP.** `serve --otlp-endpoint HOST:PORT` sends a trace of each finished request to a collector, as OTLP
  over HTTP with JSON (`sparkplug-otlp`); off unless given. A `traceparent` header makes it part of the caller's.
- **GPU (M1–M3, not built).** NVTX ranges are to be compiled into every launcher and step graph (zero
  overhead when no profiler is attached). `--profile-kernels` is to bracket each kernel family K01–K14, per
  layer, with CUDA events and report a µs breakdown; it disables graph replay and is a diagnostic mode, never
  a default. As built, two tools time the launches, with a sync after each: `bench --suite kernels` (time and
  bytes per kernel family and weight matrix) and `SPARKPLUG_KERNEL_TRACE=1` (time per kernel, on any command).

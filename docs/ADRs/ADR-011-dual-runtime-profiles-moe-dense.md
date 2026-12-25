# ADR-011: Two runtime profiles, `moe` and `dense`, resolved once per engine

**Status:** proposed (2026-12-21). Version 2, [ROADMAP.md](../ROADMAP.md) §11 track 4. **Built with this
ADR:** the profile type, its resolution from the artifact, `--profile` on `serve`, `run` and `bench`,
the validation, and the telemetry label — CPU side only, every change additive. **Built since, on the
reference backend:** a dense tenant — the `dense_gqa` architecture (Llama-3 / Mistral-dense: RMSNorm,
RoPE, GQA, SwiGLU), its converter and recipe `int4`, the `dense` row rule, chain and tree windows of up
to 16 rows, and the `tiny_dense` fixture (§ "The dense architecture"); then Muse-Glimmer with its
DFlash-2 drafter (3003815, [MUSE_W7.md](../MUSE_W7.md)). **Specified, not built:**
everything a profile does differently on the device, starting with a CUDA build of the dense attention
kernels K15 and K16. No version 1 interface changes meaning.
Tags as in [GLOSSARY.md](../GLOSSARY.md); every projection below is `[ESTIMATE]` or `[ROOFLINE]` and
comes from `tools/roofline_200tps.py`, the calculator of
[ADR-012](ADR-012-200tps-c1-roofline-and-rd-plan.md).

A **runtime profile** is the execution path an engine runs over its artifact. There are two:

- **`moe`** — the sparse path. A step holds a router and routed-expert kernels; each row reads only the
  experts it routes to, and the rows of a window share the experts they have in common.
- **`dense`** — the dense path. No router, no expert gather, no route grouping. Every row reads the same
  weights, so one pass over them serves as many rows as an activation operand holds.

`--profile auto|moe|dense` selects it; `auto`, the default, follows the artifact's tensor table. The
profile is resolved once, when the engine opens, is fixed for the engine's life, and labels every number
the engine reports. It is **not a recipe**: a recipe says how weights are stored, a runtime profile says
how a step is executed over them.

Two profiles and not one, because the cost of a verified row differs by more than an order of magnitude.
On NemoChonk-Nano one more row of a window streams 205 to 379 MB, nearly all routed experts
`[ESTIMATE: ADR-012 §2]`; in a dense model it streams no weight bytes at all. The first wants short
windows in which every row pays for itself. The second wants the operand full. One policy cannot be
right for both.

## Context

Version 1 has one architecture and one path. NemoChonk-Nano has 28 latent MoE blocks, 4 dense MLP blocks
and 8 blocks with no FFN; its step program is the fourteen kernel families of
[CUDA_KERNELS.md](../CUDA_KERNELS.md), K05 to K08 being the router and the routed experts. The
`ModelArch` trait exists "for Qwen3 MoE and Llama later" (README before e0840bd); nothing says how
the engine should treat a model without routed experts.

Three decisions are profile-shaped and are made implicitly today:

- **How many rows a step carries.** `BatchPlan` gives every slot 1 + K rows, and `drafts_for_batch`
  keeps the second draft only in programs of up to three slots ([ADR-003](ADR-003-strict-c1-v1-fifo.md)). The rule
  is right for a MoE model, where a row costs routed experts. For a dense model it leaves the operand
  mostly empty.
- **Which kernel families a step contains.** A step without routed blocks needs no K05–K08 and none of
  their launches.
- **Which levers apply.** Adaptive pruning, expert formats and co-routing mean nothing without a router;
  windows of 9 to 16 rows mean little with one ([ADR-012](ADR-012-200tps-c1-roofline-and-rd-plan.md)
  table 12).

And one vocabulary problem: [GLOSSARY.md](../GLOSSARY.md) bans "profile" for a recipe, and the CLI
keeps `--profile-kernels` for the time per kernel (planned, not built). The term here is always **runtime profile**; "the profile" below is
short for it and for nothing else.

## Considered options

| Option | Why not |
|---|---|
| One step program, the architecture decides block by block | it is what version 1 does, and it is right for kernels: NemoChonk-Nano's dense MLP blocks already run K03 only. It gives no place to the step-level decisions — rows per step, drafter, window shape — which differ by profile, not by block |
| Infer the profile, no flag | no control arm, and no way to pin the path in a benchmark report |
| A flag with a fixed default (`moe`) and no inference | every dense artifact would need the flag; forgetting it runs an idle router path and reports it as normal |
| Make it a property of the recipe, or a field of the `.splug` header | a recipe is storage; one artifact can run under two profiles (the control arm). A header field changes the format, which G-F1 holds byte-exact, and could contradict the tensor table it sits beside |
| A profile per request (an HTTP field) | a batch would mix two step programs; both sets of step graphs would be captured; the B = 1 fast path would gain a branch |
| More profiles now (`hybrid`, `tp2`) | TP = 2 is orthogonal — it splits either path across two ranks (ADR-009). No third execution policy has a roofline behind it |
| **Two profiles; `auto` from the tensor table; an explicit profile validated against the artifact; resolved once per engine; a label on every number** | **chosen** |

## Decision details

### Resolution (built)

The evidence is the artifact's tensor table and nothing else: a block that holds a `MOE_GATE` or a
`MOE_EXPERTS` tensor **routes**; a block that holds an `MLP_W1` tensor has a dense MLP. Blocks are
counted, not tensors, and the MTP block counts.

| Requested | Artifact with at least one routing block | Artifact with none |
|---|---|---|
| `auto` (default) | `moe` | `dense` |
| `moe` | `moe` | `moe`, with a warning: the router path runs idle. A control arm, not a serving configuration |
| `dense` | **refused** | `dense` |

- **`dense` on routed experts is refused, not approximated.** The dense step program has no kernel that
  could compute a routed block; reading all 512 experts of every block instead would stream 25.4 GB per
  step `[ESTIMATE: 28 × 512 × 1,769,472 B]`. The CLI exits 2 with `--profile dense: the dense runtime
  profile cannot serve this artifact: N block(s) hold a router or routed experts…`; `Engine::open`
  returns `EngineError::Config`.
- **Router settings under a resolved `dense` profile are refused, not ignored.** `--router-min-k`,
  `--router-cum-mass`, `--router-unpruned-blocks` and `--no-router-pruning` must stay at their defaults
  where no router runs. A setting that silently does nothing would make two runs look different in a
  report and identical on the device.
- **One block is enough.** NemoChonk-Nano resolves to `moe` although four of its blocks are dense MLPs:
  the profile describes the step, and its step routes.
- **Precedence** as everywhere ([API_AND_CLI.md](../API_AND_CLI.md) §1.1): `--profile` > `SPARKPLUG_PROFILE`
  > `auto`. `serve` takes it like any engine flag; that is the server-side override. There is no
  per-request override. `convert` has no profile: an artifact does not carry one.
- **Resolved before the engine's own state exists.** The CLI resolves from the tensor table as soon as
  the artifact is open: before the architecture is bound, and before the state pool and the engine
  exist. `Engine::open` resolves again from the same inputs and is the authority.
  `EngineConfig::runtime_profile` keeps what was asked for; `ModelInfo::runtime_profile` holds the
  request, the result and the evidence.

In code: `sparkplug_core::profile` (`RuntimeProfile`, `ResolvedProfile`, `ProfileEvidence`,
`ProfileResolution`, `ProfileError`) and `engine::resolve_runtime_profile`.

### What the two profiles do differently

"Built" means on this branch. "v1" means version 1 already behaves this way and the profile names it.
Everything else is specified here and built only behind the gate in the last column.

| | `moe` | `dense` | State |
|---|---|---|---|
| **Step program** | K01–K14: router `K05`, routed experts `K06`/`K07` (W25) or `K08` (MXFP4) | no K05–K08: no gate scores, no top-k, no route grouping, no expert gather, no `w25_reduce_norm` | built on the reference backend: `DenseArch` emits K01–K04, K13, K14 and the dense attention families K15, K16, and a test pins that set. No CUDA K15 / K16 yet (ADR-012 E-D1) |
| **Dense linears** | `K03` for the trunk: one row through the 4-bit integer tensor core, more rows through the FP16 path | the same family is the whole FFN: GEMV for one row, GEMM over the window, the next launch's first lines issued behind the current one's | v1 kernels; ≥ 200 GB/s over 8 and 16 rows is ADR-012's G-W8 and G-W16 |
| **Rows of a step** | a row must pay for itself: π(row) > row bytes ÷ bytes per emitted token | the operand is filled: concurrency first, speculation with what is left | marginal-row rule: ADR-012 §2 |
| **K per batch** | requested K for B ≤ 3, else at most 1 (ADR-003's rule for a fixed K: rows of different slots share few experts); where K is not fixed, the engine picks it by what a row costs | `min(requested K, ⌊R ÷ B⌋ − 1)`, R = 8 rows with one activation operand, 16 with two | built: `speculation::k_for_batch` over the rows of a step program, `speculation::program_rows`: R under `dense`, the backend's (`Backend::max_program_rows`) under `moe`. The engine's dense K is 0 unless the artifact has a drafter (DFlash-2 beside Muse-Glimmer: up to 7), and a dense program takes one slot (`ModelArch::max_step_entries`) |
| **Window at B = 1** | a chain, K = 2 (v1). Up to K = 7 in one operand, only with a drafter that earns it | K = 6…7 in one operand, K = 8…12 (up to 15) in two | `moe`: built, K ≤ 7 over a state ring of K + 2 entries (`--mtp-k`, `WindowLimits`); 2 is the default, and the fastest with the MTP drafter ([M2_NOTES.md](../M2_NOTES.md)). `dense`: windows of up to 16 rows built at the architecture seam (`BoundDense::emit_window`, `SpeculationConfig::dense_default` = a deep tree of K = 12), equal bit for bit to sequential decoding on the reference backend; the engine runs up to 8 rows, where DFlash-2 drafts them, and nothing drafts longer ones yet. Beyond: ADR-012 E-S1, E-S3, E-S5 |
| **Draft trees** | closed until sibling rows are shown to co-route ≥ 50% | allowed: a sibling costs no weight bytes | `dense`: built on the reference backend — K16 attends each row to its ancestors (a parent list), `speculation::verify_tree` picks the accepted path, K15 moves its KV rows into place. `moe`: closed (ADR-012 E-S4) |
| **Drafter** | the MTP block, one pass per draft token (125.1 MB each with levers L1 and L2 `[ESTIMATE]`); lookup drafts where a suffix match pays | a dedicated light drafter: one pass per step for the whole window (the shape of DFlash), a chained block where K is small (the shape of the MTP block and of EAGLE-3), or a small model of the same family; lookup drafts | ADR-012 E-S2, E-S3; `dense`: DFlash-2 for Muse-Glimmer built on the reference backend ([MUSE_W7.md](../MUSE_W7.md) §4) |
| **Routing** | adaptive pruning per row (`--router-min-k 6`, `--router-cum-mass 0.90`; mean active k 8.46); each distinct expert of a window read once | none; the router flags are refused | v1 |
| **Union-aware routing** | optional and `lossy`: rows after the first prefer experts already in the window | not applicable | ADR-012 E-B1 |
| **Expert formats** | `W25Q2` 2.25 bpw, `MXFP4` 4.25 bpw (default since [ADR-018](ADR-018-mxfp4-experts-by-default.md)), trellis `exl3-2.0` 2.07 bpw and the 1.5 / 2.0-bit hybrid, 1.82 bpw; a live-tile count per expert where dead hidden units were removed | none | v1 for the first two; ADR-010, ADR-012 E-B2, E-B3 |
| **Trunk formats** | `INT4G32_T16` 4.625 bpw; `MXFP8_T16` 8.25 bpw for DSA and latent projections, protected ([ADR-004](ADR-004-w25-int4-mxfp8-quantization-recipe.md)); router gates BF16 | `INT4G32_T16` (default). Candidates, each a new format id with its own K03 entry point and quality gates: `MXFP4` as a linear format, an EXL3-style trellis at 3.0 to 4.0 bits, NVFP4 `[UNVERIFIED: its layout, and a tensor-core path for it on sm_121a]` | v1 for INT4-g32 and MXFP8; candidates not built |
| **LM head** | Q2 screen once per window, exact INT4 rescore; the draft head on its shortlist | the same, without a draft head | v1 (M2: the screen, and the draft head's as lever L1, run on the device); `dense`: the screen and the exact rescore built, a test holds them to the full head; ADR-012 E-B4 |
| **L2 cache** | persistence window on router gates, if the device offers one | nothing small and hot enough to pin | ADR-012 E-B5; worth ≤ 0.6% `[ROOFLINE]` |
| **Telemetry** | `runtime_profile="moe"` | `runtime_profile="dense"` | built |

The brief's lists map onto this table as follows. `moe`: W25 / EXL3 at ≤ 2.25 bpw (expert formats),
adaptive top-k (routing), the dead-neuron mask (the live-tile count), batch-aware co-routing (the
once-per-window read, and union-aware routing beyond it), L2 pinning (L2 cache), MTP and tree
verification (window, draft trees). `dense`: no router or scatter-gather (step program), fused GEMV /
GEMM over FP4-class formats (dense linears, trunk formats), a long window amortising the whole model
over the verification rows (K per batch, window), a dedicated light drafter (drafter).

### The speculation policies, stated once

- **`moe`: a row must pay.** Adding a row raises tok/s only if its path probability exceeds its bytes
  divided by the bytes the step already spends per emitted token. At 200 tok/s that is π > 0.34 for a
  second row and π > 0.18 for a ninth, before the row's own drafter pass is counted `[ESTIMATE:
  ADR-012 §2]`. The shipped drafter's first draft has π = 0.65 and its second π = 0.40; with its
  drafter pass the second needs 0.42, so at 200 tok/s it no longer pays. Windows stay short, and the
  lever is the drafter's acceptance, not the window's size.
- **`dense`: the operand is full.** Every step reads the whole model whatever its rows. With R rows of
  operand and B slots, each slot gets ⌊R ÷ B⌋ rows: one for its emitted token, the rest for drafts.
  Concurrency and speculation are the same resource. The binding cost is the drafter's bytes, which is
  why a one-pass drafter is the design point: for a model of Llama-3.1-8B's size, 200 tok/s needs
  mean_a = 5.29 with one and 6.67 with a chained one at K = 8 `[ESTIMATE: ADR-012 §6]`.

### Continuous batching and the B = 1 fast path

Nothing about ticks, the FIFO queue or the batch changes ([ADR-003](ADR-003-strict-c1-v1-fifo.md)):

- B = 1…16 as ADR-003 has it: step programs of up to 16 slots and 32 rows, and as many programs a tick as
  the slots need. A profile adds no shape of a step program, so none to the graphs that are kept for
  them: an engine has one profile, so the profile is a property of the whole table of graphs.
- The requests of a batch are never reordered or grouped by profile, by routes or by anything else. An
  engine has one profile, so a batch has one.
- **The B = 1 fast path costs nothing more.** The profile is resolved before the engine thread starts
  and reaches it as one byte. No decision in a tick reads it: the only use per request is copying the
  label into the request record. On the device the profile will choose which step program is emitted
  and captured; a captured graph has no profile branch in it. The step program of one slot at K = 2 is
  untouched.
- Rows per step under `dense` (built in `k_for_batch`): B = 1 → K ≤ 15 with two operands; B = 2 → K ≤ 7;
  B = 4 → K ≤ 3; B = 8 → K ≤ 1; B = 16 → K = 0. With one operand, which is what
  the engine plans with: B = 1 → 7, 2 → 3, 3 and 4 → 1, 5 and above → 0. A program has one slot as long as
  K15 and K16 take one, so the first of these holds at every B. Under `moe` the rule of ADR-003 stands until
  an experiment of ADR-012 changes it.

### The dense architecture (built, reference backend)

`sparkplug_models::DenseArch` (`dense_gqa`, and `tiny_dense` for tests) runs, per block: K02 RMSNorm;
one K03 / K04 launch for the stacked q, k, v projection; **K15** `gqa_kv` (RoPE on q and k, rotate-half,
and the append of K and V to the slot's arena); **K16** `gqa_attend` (causal grouped-query attention,
or tree attention over a parent list); K03 / K04 for the output projection with a residual epilogue;
K02; the gate projection, then the up projection with a SwiGLU epilogue (`silu(gate) ⊙ up`), then the
down projection with a residual epilogue. Then the final norm, the INT4 head with its Q2 screen, K14.
`ModelArch::needs_dense_kernels` makes the engine refuse a backend without them, and the CLI refuses
`--backend cuda` and `shadow` for a dense artifact (exit 4); `auto` picks the reference backend.

- **K15 and K16 are outside `KernelCall`.** They go through `Backend::launch_dense(&DenseCall)`, a
  provided method that answers `Unsupported` unless a backend implements it, so the C header, the ABI
  layout and every existing backend are unchanged. The reference backend implements both.
- **State.** One KV arena per slot whose position-major rows pack every layer's K and V in BF16, so a
  model may have any number of layers. A prefix resumes at any position; rolling back is moving
  `context_len`. The prefix cache works unchanged.
- **Windows.** The engine runs a dense artifact at K = 0, or at up to K = 7 if it has a drafter, as
  Muse-Glimmer's may ([MUSE_W7.md](../MUSE_W7.md) §4); K14 verifies at most 8
  rows of the control block's window. `BoundDense::emit_window` runs up to 16 rows — a chain or a tree,
  ids from a buffer of its own — and `emit_kv_moves` commits an accepted tree path. Tests hold a chain
  of K = 6, 7, 12 and 15 to sequential decoding bit for bit, KV arena included, and three trees — a deep
  tree of K = 12 over 16 rows, a comb of depth 4 and width 2, a hand-made one of 7 rows — to each row's
  own path decoded sequentially, before and after the commit.
- **Conversion.** `sparkplug convert` takes a consolidated (Mistral) or a Hugging Face (Llama, Mistral)
  checkpoint; both give the same payload, byte for byte. `--recipe auto`, the default, chooses `int4`
  for a checkpoint without routed experts ([WEIGHT_FORMAT.md](../WEIGHT_FORMAT.md) §4.4). (2026-12-23: since 3003815
  it chooses `packed-int4` for Muse-Glimmer's INT4 release, whose codes it keeps: §4.5 there.)
- **Correctness reference.** The `tiny_dense` fixture's weights convert exactly, and a textbook f64
  forward pass over the *source* checkpoint, in the source's own RoPE convention, is the oracle. The
  engine's logprobs stay within 0.0169, 0.0166 and 0.0222 of it, as a fraction of the standard deviation
  of a position's logits, over 24 positions × the top 8 tokens, for the consolidated, the tied Hugging
  Face and the Llama 3.1 RoPE variants; the bound asserted is 0.04 `[MEASURED: cargo test -p
  sparkplug-models --test dense, reference backend, CPU, 2026-12-21]`. The difference is BF16 activations
  between kernels. Disabling the converter's RoPE permutation fails that test.
- **Not measured:** any throughput. No dense number in this ADR or in ADR-012 comes from a dense
  model running on the device; they remain `[ESTIMATE]` and `[ROOFLINE]`.

### Telemetry (built)

The profile sits beside the mode tag everywhere a number is reported. The two are orthogonal:
`lossless_k0`, `speculative` and `lossy` say whether tokens can differ; the profile says which path
produced them.

| Where | What |
|---|---|
| `/metrics` | `sparkplug_runtime_profile{runtime_profile="moe",requested="auto"} 1` and the same series at 0 for the other profile. Present with telemetry off: it is a label, not a measurement |
| Request record (`--trace-out`, the flight recorder) | `"runtime_profile":"moe"` after `"mode"`; the file's first line carries `runtime_profile` and `runtime_profile_requested` |
| `GET /v1/models` | `x_sparkplug.runtime_profile`, `x_sparkplug.runtime_profile_requested` |
| `bench` | `· profile moe ·` in the headline; `runtime_profile` and `runtime_profile_requested` in the report and under its `target`, `runtime_profile` in every decode pass, the request under `config.engine.profile`; a row of the Markdown report; a difference in `--compare` when two reports disagree. `--suite cold-start` passes `--profile` to the `serve` it spawns and reads the profile back from its `/metrics`; `--url` reads it from the server's `/v1/models` |
| `run` | `timings.runtime_profile` with `--json`; `profile moe, mode …` with `--stats` |
| Start-up log | its own line before the memory plan: `runtime profile moe (requested auto; 2 routed and 1 dense-MLP blocks)` |

One info series, not a new label on every existing series: the profile is constant for a process, the
existing series keep their names and label sets, and a dashboard joins on it as it does on `build_info`.
When the per-profile windows exist, three series follow (specified): rows per step as a histogram,
`mtp_drafted_total` and `mtp_accepted_total` with positions beyond 1, and a `source` label for drafts.
The last two exist since e41fb5e: seven positions, and `source` on `draft_tokens_total`.

### Tests (built)

Resolution and its errors (`sparkplug-core`, `profile` and `engine`), the label with telemetry on and
off (`telemetry`), the flag, its environment variable and the refusal as exit 2 (`sparkplug-cli`), the
label on a benchmark's headline, report and comparison and on a cold start's child (`sparkplug-cli`,
`bench`), the engine on the tiny fixture under `auto` and `moe` with identical tokens, and the profile
beside each mode tag (`sparkplug-models/tests/profile.rs`), `/v1/models` and `/metrics`
(`sparkplug-server`). The tiny fixture has two routing blocks and one dense MLP block, so `auto`
resolves to `moe` there; `dense` is covered on synthetic tensor tables and as a refusal.

The dense architecture adds: K03's SwiGLU epilogue, K15 and K16 (causal, tree, KV moves), the row rule
and window shapes (`sparkplug-core`); the converter in both layouts, its refusals, and the fixture
(`sparkplug-format`, `tests/dense.rs`); the engine on `tiny_dense` under `auto`, `dense` and the `moe`
control arm with identical tokens, the refusal of router settings and of a backend without K15 / K16,
the oracle, prefill against decode, the prefix cache, the Q2 screen, concurrent slots, chain and tree
windows (`sparkplug-models/tests/dense.rs`); `convert`, `run --profile dense|auto|moe`, `serve` and
`bench` on a converted dense fixture (`sparkplug-cli`).

## Consequences

- Every throughput number now says which path produced it. A `moe` number and a `dense` number are not
  comparable without saying so, and reports make that visible.
- "Profile" has three meanings in the project and the glossary separates them: **runtime profile**
  (this ADR), the kernel profiler (`bench --suite kernels`; `--profile-kernels` is not built), and — banned — a recipe.
- `dense` has a tenant, on the reference backend only: `DenseArch`. The seam was in place before the
  second architecture and it took it without a change to the resolution, the flag or the label.
- An explicit `moe` on a dense artifact is a supported control arm: it measures what the router and
  gather seams cost when they have nothing to do.
- Added surface, all additive: one flag and one environment variable on three subcommands (2026-12-23: and
  on `doctor`, which takes the flags of `serve`), one field
  each in `EngineConfig`, `ModelInfo` and `RequestRecord`, one error type that converts to
  `EngineError::Config`, JSON keys, one metric. A client that ignores unknown keys sees no difference;
  Rust code that builds those structs without `..Default::default()` names one more field.
- The rows of a step program follow from the resolved profile (`speculation::program_rows`); under `moe`
  they are the backend's, so its batching is what it is without profiles.
- The device side is untouched. The dense architecture's attention families K15 and K16 have no CUDA
  build, so a dense artifact runs on the reference backend only; which graphs are captured per profile
  is decided with that build.

## Adversarial grill-me Q&A

**1. There is no dense model in sparkplug. Why a `dense` profile now?** Because the decision it carries
is being made anyway, implicitly, by `BatchPlan` and by every lever discussion: how many rows a step
should hold. ADR-012 shows the answer differs between the two kinds of model by the full width of the
operand. Writing it as a profile costs a type, a flag and a label today. Discovering it while porting a
second architecture would mean changing the batching rule, the telemetry contract and the CLI in the
same change as the port.

**2. Why is this not just the recipe?** A recipe assigns a tensor format to every weight; it is a
property of the artifact and is fixed at conversion. A runtime profile is a property of the engine. The
same `w25-int4-mxfp8` artifact has one recipe and could be run as a control under a different path; the
same profile serves two recipes. Folding them would also put an execution policy into a file format that
G-F1 holds byte-exact.

**3. Why infer from the tensor table and not from the header's architecture id?** The architecture id
says which code emits the step; it does not say whether a given artifact of that architecture routes.
The tensor table does, with no new field and no format change. If a header field is ever added it can
only be a hint: a `dense` hint on an artifact whose table holds routed experts must still be refused.

**4. NemoChonk-Nano has four dense MLP blocks. Is `moe` right for it?** Yes. The profile is a property
of the step, and its step routes in 28 blocks. Its dense blocks run K03 and nothing else under either
name — that is the architecture's emission, not the profile's. What the profile decides is the step-level
policy, and for this model every extra row pays for routed experts.

**5. What does `--profile dense` do on NemoChonk-Nano?** It exits 2 once the tensor table has been read,
before an architecture is bound or an engine exists. There is no meaningful dense execution of a routed
block: skipping the experts changes the model, and reading
all of them is 25.4 GB per step, 113 ms at 225 GB/s for that term alone `[ROOFLINE]`. A flag that
silently fell back to `moe` would put the wrong label on every number that follows.

**6. And `--profile moe` on a dense artifact — why allow that?** As a control arm. It runs the same
model through a step that still has the router's seams, and the difference to `dense` is what those
seams cost. It warns, it is labelled `requested="moe"`, and `auto` never chooses it.

**7. "Zero overhead at B = 1." Where is the proof?** In what reads the profile. `Engine::open` resolves
it once. The engine thread receives one byte. No branch in the tick loop, in `BatchPlan` or in the step
depends on it; the request record copies it. On the device it will select the program captured at open,
and a replayed graph cannot branch on it. No existing assertion was changed, including those that pin the
B = 1 plan; the request record gained one key and lost none.

**8. The speculation policy is in the profile. What is `--mtp-k` for, then?** It stays what it is: the K
a request asks for. The profile supplies the bound and the rule that turns a requested K into the K of a
batch — K for B ≤ 3 and at most 1 beyond under `moe`, ⌊R ÷ B⌋ − 1 under `dense`. A request can always ask
for less.

**9. Under `dense`, more concurrency means shorter windows. Is that not a regression for each user?** It
is the trade the operand forces, and it is the right one: at B = 4 four tokens are certain every step,
where four more draft rows for one slot would add fewer than four expected tokens. Total tok/s rises
with B; per-request tok/s falls, as it does under `moe` when K drops to 1 above three slots. The rule
makes the exchange rate explicit instead of fixing it at "one draft above three".

**10. Why no per-request override?** Because a profile is a set of captured step graphs and a row rule,
not a sampling parameter. Two profiles in one engine would capture both sets, could not share a batch,
and would put a branch on the fast path. An operator who needs both runs two engines; the label tells
their numbers apart.

**11. The brief gives `moe` L2 pinning, a dead-neuron mask and co-routing on verification trees. Where
are they?** In the table, each behind its experiment, and ADR-012 prices them: the L2 cache holds 24 MiB
of a 3,900 MB step (≤ 0.6% `[ROOFLINE]`), dead hidden units are 1.95% of routed-expert bytes (+0.5%
`[ESTIMATE]`), and trees on
this path wait for a measurement of sibling co-routing. They belong to the `moe` profile because they
are meaningless without a router. None of them is a default, and none of them is what makes the profile
worth having: the row rule is.

**12. What would make this ADR wrong?** A measurement showing that rows cost about the same on both
paths — that sibling and successor rows of a MoE window reuse nearly all their experts. Then one policy,
"fill the operand", would serve both, and the profile would shrink to a kernel-dispatch detail. ADR-012's
route census (E-M3) is that measurement.

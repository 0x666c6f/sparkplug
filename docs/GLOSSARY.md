# sparkplug — Glossary

The ubiquitous language of the project. Every document, type name, metric name and log line uses these
terms with exactly these meanings. Definitions say what a thing **is**; how it is built lives in
[ARCHITECTURE.md](ARCHITECTURE.md), [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) and
[CUDA_KERNELS.md](CUDA_KERNELS.md).

Vocabulary for describing the code itself (**module**, **interface**, **implementation**, **depth**,
**seam**, **adapter**, **leverage**, **locality**) follows the `codebase-design` skill and is not
redefined here. The words "component", "service", "API" (for a module's surface) and "boundary" are not used.

---

## Hardware and performance

**Spark A**:
The single NVIDIA DGX Spark machine this project targets and on which every measured number in these documents was taken.
_Avoid_: the box, the server, the node

**Spark B**:
The second DGX Spark, cabled to Spark A through their ConnectX-7 ports; used only as rank 1 of TP = 2 (version 2).
_Avoid_: the other box, the peer node

**GB10**:
The system-on-chip inside a DGX Spark: a Blackwell-generation GPU with compute capability `sm_121a` sharing one pool of LPDDR5X memory with a 20-core Arm CPU.
_Avoid_: the card, the GPU board, DGX

**Unified memory**:
The single physical LPDDR5X pool that both the CPU and the GPU of the GB10 address; there is no separate VRAM.
_Avoid_: VRAM, device memory, shared memory (that term is reserved for CUDA per-block shared memory)

**Peak bandwidth**:
The theoretical memory bandwidth of the GB10, 273 GB/s.
_Avoid_: max speed, bus speed

**Practical bandwidth**:
The sustained bandwidth a well-written streaming kernel reaches on the GB10, taken as 225 GB/s in every projection.
_Avoid_: real bandwidth, achieved bandwidth

**Conservative bandwidth**:
The pessimistic planning figure of 200 GB/s used to show what happens if kernels under-deliver.

**Bandwidth roofline**:
The lower bound on the time of an operation obtained by dividing the bytes it must read from memory by a bandwidth.
_Avoid_: speed limit, theoretical max

**Streamed bytes**:
The bytes a step must pull from memory outside the L2 cache: weights it touches plus state it reads and writes.
_Avoid_: memory traffic, I/O

**Streaming time**:
Streamed bytes divided by the practical bandwidth.

**Step residual**:
The part of a step's wall time that is not streaming time: launch gaps, compute-bound math, synchronisation and host work.
_Avoid_: overhead (too vague), ρ (the study's per-row symbol; the unit is always stated)

**Effective bandwidth**:
The bytes a kernel reads divided by its measured wall time, launch included.

**Weight-stationary kernel**:
A kernel that reads every weight byte of its tensor exactly once per call and applies it to all rows of the window in that single pass.

**Cold start**:
The interval from process `exec` to the first moment `/healthz` reports ready, with the artifact already resident in the page cache.
_Avoid_: boot time, load time, warm-up

**Cold-disk start**:
A cold start with the artifact absent from the page cache; reported, never gated.

**Cold prefill**:
A prefill that finds no usable prefix in the prefix cache.

**TTFT**:
Time from a request being accepted to its first streamed token.

**ITL**:
Time between two consecutive streamed chunks of one response.
_Avoid_: token latency (a chunk can carry up to 1 + K tokens)

**Warm pass**:
A benchmark repetition of a prompt whose prefix is already in the prefix cache.

**c1**:
Exactly one request being generated at any instant; `c8` is eight. The decode gates are measured at c1 (the
B = 1 fast path); version 1 serves up to `--max-concurrency` (default 8) requests at once.
_Avoid_: single-threaded, batch size 1, concurrency level

**Mode tag**:
The label every telemetry record and `bench` report carries: `lossless_k0` (K = 0, default router and head),
`speculative` (K > 0, distribution-preserving) or `lossy` (a router or head setting more aggressive than the
defaults). Numbers with different mode tags are not comparable.

**mean_a**:
Tokens emitted per decode step of a request, excluding the first-token step; zero without any decode step. A step
emits its accepted drafts and one token more, unless an accepted draft is a stop token: nothing comes behind that.
_Avoid_: acceptance rate (that is accepted ÷ drafted)

**Event gap**:
The client-observed time between consecutive streamed events (SSE chunks over HTTP), reported as
p50/p95/p99/max next to the engine-side ITL.

---

## Model

**NemoChonk-Nano**:
The target model of version 1, `NemoChonk-Nano-95B-A7B`: 40 blocks, 512 routed experts per MoE layer, 262,144-token vocabulary.
_Avoid_: ML5, Mistral 5 Nano, the model (when another architecture could be meant)

**Sublayer**:
One character of the checkpoint's 72-character hybrid layer pattern; the unit the checkpoint numbers its tensors by.
_Avoid_: layer (ambiguous)

**Block**:
One mixer plus the feed-forward sublayer that follows it, if any; the unit the runtime numbers by (0–39).
_Avoid_: layer, decoder layer

**Mixer**:
The sequence-mixing half of a block: either a GDP mixer or a DSA mixer.
_Avoid_: attention (only the DSA mixer attends)

**GDP mixer**:
A Gated DeltaProduct mixer: a recurrent sequence mixer whose whole memory of the past is a fixed-size matrix state per head (pattern character `M`).
_Avoid_: Mamba layer, linear attention, RNN layer

**DSA mixer**:
A sparse multi-query attention mixer whose attended positions are chosen per token by an indexer (pattern character `*`).
_Avoid_: full attention, SMQA layer, attention layer

**Sparse MQA**:
The attention computation inside a DSA mixer: 16 query heads share one key/value head and attend only to the selected positions.

**Indexer**:
The small scoring network of a DSA mixer that ranks all earlier positions for the current token and selects the top 2,048.
_Avoid_: retriever, selector

**Indexer key**:
The per-position vector the indexer scores against.

**FFN**:
The feed-forward half of a block: a dense MLP, a latent MoE, or absent.

**Dense MLP**:
A plain two-matrix FFN with a clamped ReLU² activation (pattern character `-`); four blocks have one.

**Latent MoE**:
The mixture-of-experts FFN (pattern character `E`): the residual is projected to a 768-wide latent, routed experts act there, and the result is projected back and added to a shared expert's output. 28 blocks have one.
_Avoid_: MoE layer (acceptable only where no other MoE exists), sparse FFN

**Routed expert**:
One of the 512 small two-matrix networks of a latent MoE, of which at most 10 run for a given token.
_Avoid_: expert (when the shared expert could be meant)

**Shared expert**:
The single always-on two-matrix network of a latent MoE that runs for every token at full width.

**Shortcut**:
The normalized pre-mixer residual read that feeds a latent MoE's router and latent projection.

**Router**:
The part of a latent MoE that scores the 512 routed experts for a token and selects and weights them.
_Avoid_: gate (the gate is the router's weight matrix)

**Route**:
One (token, routed expert, weight) triple produced by the router.

**Active k**:
The number of routes a token keeps after adaptive pruning; at most 10.
_Avoid_: top-k (that is the fixed 10 before pruning)

**Adaptive pruning**:
Dropping a token's weakest routes once the stronger ones hold enough of the routing mass.

**Clamped ReLU²**:
The FFN activation `relu(16·tanh(x/16))²`.
_Avoid_: squared ReLU (omits the clamp), activation

**Wide residual**:
The model's residual state: three parallel 3,072-wide streams per token that sublayers read as a learned mix and write with learned gains and retention.
_Avoid_: hidden state, residual stream (singular)

**Stream** (residual):
One of the three 3,072-wide vectors of the wide residual. Always qualified ("residual stream") where CUDA streams could be meant.

**Trunk**:
All 40 blocks, excluding embeddings, LM head and MTP drafter.
_Avoid_: backbone, body

**Dense trunk**:
Every trunk weight that is read for every token regardless of routing: everything except routed experts.

**LM head**:
The 262,144 × 3,072 output matrix that turns the final hidden vector into logits.
_Avoid_: unembedding, output layer, classifier

**MTP drafter**:
The model's built-in one-block draft network that proposes the next tokens from the trunk's final hidden vector.
_Avoid_: draft model, speculator, assistant model

**Draft head**:
The reduced LM head the MTP drafter uses, restricted to the shortlist.

**Shortlist**:
The fixed, sorted list of token ids the draft head can propose.

**NoPE**:
The property that the model uses no positional encoding of any kind.

---

## Quantization and the artifact

**bpw**:
Stored bits per weight, scales and zero points included.

**Recipe**:
A named assignment of one tensor format to every weight of a model. Version 1 defines `mxfp4` (the default since [ADR-018](ADRs/ADR-018-mxfp4-experts-by-default.md)) and `w25-int4-mxfp8` (the default before, on which the gates of speed are defined); `int4`, `packed-int4`, `fp8`, `nvfp4` and `int4-fp8` came with later architectures.
_Avoid_: quantization config, scheme, profile

**W25**:
The 2.25 bpw routed-expert format: weights rotated by a 64-point Hadamard transform, quantized to four non-uniform levels, with one FP16 scale per 64 weights.
_Avoid_: 2-bit, Q2 (reserved for the LM-head screen), WHT format

**WHT64 rotation**:
The fixed signed 64-point Walsh–Hadamard transform applied to an expert's input in blocks of 64 so that it meets W25 weights in their rotated basis.

**INT4-g32**:
The 4.625 bpw asymmetric 4-bit format with one scale and one zero point per 32 input columns of a row.
_Avoid_: INT4 (without the group size, when precision matters), W4

**MXFP8**:
The 8.25 bpw format of FP8 E4M3 values with one power-of-two scale per 32 input columns of a row.

**MXFP4**:
The 4.25 bpw format of FP4 E2M1 values with one power-of-two scale per 32 input columns of a row; the checkpoint's native routed-expert format.

**Q2 screen**:
A 2.5 bpw approximation of the LM head used only to find the few vocabulary rows worth scoring exactly.
_Avoid_: Q2 head, approximate head

**Rescore**:
Recomputing the exact INT4-g32 logits of the rows the Q2 screen kept.

**Candidate**:
A token the Q2 screen kept for a row: its exact logit is rescored and the token can be sampled.

**Audit** (of the Q2 screen):
Checking a screened step against the full LM head: whether the tokens emitted from the candidates are the tokens the full logits give.

**Artifact**:
One `.splug` file: a complete, self-describing, memory-mappable model for one architecture and one recipe.
_Avoid_: checkpoint (that is the upstream SafeTensors input), model file, weights file, bundle

**Checkpoint**:
(1) The upstream SafeTensors distribution of the model, input to the converter. (2) A GDP checkpoint — always written in full where the two could be confused.

**Section**:
A contiguous range of an artifact with an entry in its section table. A payload section begins on a 2 MiB boundary and holds tensors that are loaded and advised as a unit; a metadata section lies in the index region before them.
_Avoid_: segment, chunk, shard (a shard is an upstream SafeTensors file)

**Tile**:
Sixteen consecutive output rows of a matrix stored in the element order a tensor-core instruction consumes.
_Avoid_: block (reserved for model blocks and CUDA thread blocks), chunk

**Tensor descriptor**:
The fixed 128-byte record that tells a loader where one tensor is, how it is encoded and how to check it.

**Residency tier**:
One of the ways an artifact's bytes become readable by the GPU: registered zero-copy, pageable zero-copy, pinned copy, device copy, or hybrid (hot sections as a device copy, the rest pageable zero-copy).
_Avoid_: load mode, backend

**Device allocation**:
Memory obtained from `cudaMalloc`, as opposed to host memory (the page cache, pinned or registered host allocations); both are the same unified memory, but a kernel streams a device allocation at 233 GB/s and host memory at about 162 GB/s on the GB10.
_Avoid_: VRAM; "device memory" is acceptable only in this sense, never for unified memory as a whole

**Converter**:
The module behind `sparkplug convert` that turns a checkpoint (plus a W25 expert file and a shortlist) into an artifact.

---

## Runtime

**Engine**:
The module that owns one loaded artifact, its state and the GPU, and turns a generation request into a stream of tokens.
_Avoid_: runtime, model runner, executor, worker

**Runtime profile**:
The execution path an engine runs over its artifact: `moe` (router and routed-expert kernels in the step; a row reads only the experts it routes to) or `dense` (neither). Resolved once when the engine opens — `auto` follows the tensor table — fixed for the engine's life, and a label on every number it reports. Not a recipe: a recipe is how weights are stored.
_Avoid_: profile (alone), mode (that is the mode tag), execution mode, path

**Request**:
One call to generate: a token prompt, sampling parameters and limits.

**Turn**:
One request seen as a step of a longer conversation whose earlier part is likely in the prefix cache.

**Prefill**:
Running the trunk over prompt tokens that are not yet in state, producing state but no sampled tokens until the last one.
_Avoid_: prompt processing, encode

**Step**:
One trunk pass during decode over a window, followed by head, sampling, verification and drafting. One step emits 1 to 1 + K tokens per slot.
_Avoid_: iteration, forward, tick

**Tick**:
One round of the engine thread: one prefill pass for one request that still has prompt to read, or for a few that have little, then a decode step for every decoding request, in one batch or in a few.

**Batch**:
The decoding slots of one tick that share a step program, B of them (at most 16), run by the step graph captured for that B. The engine picks its K, or it is fixed: K = 2 up to B = 3, K = 1 above.
_Avoid_: batch (for the rows of one slot's window)

**B = 1 fast path**:
A batch of one slot: the full-step graph for B = 1, the configuration of the decode gates.

**Step program**:
The kernel launches of one decode step over the windows of one or more slots, in one pass over the weights; its shape decides which step graph it can replay. At most 16 entries and 32 rows.
_Avoid_: batch step, joint step

**Entry** (of a step program):
One slot's window in a step program, with its own step control block, drafts, sampling and fallbacks.
_Avoid_: lane, sequence, batch element

**Row**:
One token position's vector travelling through a pass. A decode step has B × (1 + K) rows; row `r` belongs to entry `r div entry_rows`.
_Avoid_: batch element, sequence

**Window**:
The rows of one decode step: the last emitted token followed by the K draft tokens.

**K**:
The number of draft tokens a window holds (0 to 7). `--mtp-k` (default 2) is the most that the MTP drafter makes; within it a K policy decides, or a request that names its K.
_Avoid_: MTP depth (the checkpoint's `depth` field means something else), speculative length

**Draft**:
A token proposed for a future position: by the MTP drafter, by a host drafter that copies how a repeated text went on, or by a constraint that leaves only one token.
_Avoid_: speculative token, guess

**Verification**:
Deciding, row by row, whether the token sampled from the trunk's distribution equals the draft that was fed to the next row.

**Commit row**:
The last row of a window that verification keeps: the row whose sampled token is the step's last emitted token.

**Acceptance rate**:
Accepted drafts divided by proposed drafts.

**Emitted token**:
A token that has been sampled from the trunk's own distribution and is final.
_Avoid_: output token, generated token (ambiguous with drafts)

**Exact decode**:
Decode in which every emitted token is sampled from the trunk's full-precision-of-recipe logits with K = 0 and no Q2 screen.

**Eager mode**:
Executing a step by launching each kernel individually from the host.

**Step graph**:
One CUDA Graph that contains an entire decode step, from embedding the window to writing the next drafts.
_Avoid_: full graph, captured graph, compiled step

**Step control block**:
The small fixed-layout record in unified memory through which the host and a step graph exchange positions, token ids, sampling parameters, counters and results.
_Avoid_: step args, context struct

**Kernel family**:
The kernels that do one job of a step and the launcher that fronts them; the unit of the kernel inventory (K01–K14, and K15–K19 for later architectures, on the reference backend only).
_Avoid_: op, primitive, kernel (alone, when the family is meant)

**Entry point**:
One `__global__` CUDA function inside a kernel family.

**Launcher**:
The `extern "C"` function of a kernel family that enqueues its entry points on a CUDA stream. The EAGLE-3 drafter has two more, which run kernels of K02 and K03.

**Backend**:
An adapter that executes launcher calls: the CUDA backend on the GPU, the reference backend on the CPU.

**Reference backend**:
The slow, scalar, CPU-only backend that defines the expected numerical result of every kernel family.
_Avoid_: CPU fallback (it is a test oracle, not a serving path), emulator

**Sampler**:
The module that turns a row of logits and sampling parameters into one token id.

---

## State and the prefix cache

**Slot**:
The complete, independent state of one sequence: its KV arena, GDP state, checkpoints and token history.
_Avoid_: session, context, cache entry, sequence state

**KV arena**:
A slot's contiguous, position-indexed store of KV rows and indexer keys for every DSA mixer and the MTP drafter.
_Avoid_: KV cache (reserved for casual prose), block pool, paged cache

**KV row**:
The 528-byte FP8 key-and-value record of one position in one DSA mixer.

**GDP state**:
For one GDP mixer: the recurrent matrix state of its 24 heads plus its conv window.
_Avoid_: mamba state, hidden state, RNN state

**Conv window**:
The three most recent raw pre-convolution inputs a GDP mixer needs to continue its causal convolution.

**State ring**:
The small set of per-row GDP state copies a step writes so that any accepted prefix of the window can become the committed state.

**Commit**:
Making the state after the last emitted token the slot's current state.

**Rollback**:
Discarding the state of rejected draft rows; for the KV arena this is a length truncation.

**GDP checkpoint**:
A saved copy of every GDP mixer's GDP state at one position.
_Avoid_: snapshot, mamba checkpoint, state block

**Checkpoint grid**:
The multiples of 64 tokens. A GDP checkpoint lies on it, or directly before the last token of a prompt.

**Anchor**:
A GDP checkpoint kept at a coarse fixed interval so that deep rewinds stay cheap.

**Turn checkpoint**:
The GDP checkpoint at the last grid position at or before the end of a prompt or of a response, before the last token of a prompt, or where a prompt leaves the closest cached history.

**Branch checkpoint**:
The turn checkpoint where a prompt parts from a cached history that goes on another way: the end of a prefix that two requests have shared.
_Avoid_: fork checkpoint

**Prefix cache**:
What is kept of finished requests so that a later request sharing a token prefix can resume instead of recompute: their slots, and where they are on, the RAM tier and the SSD prefix cache.
_Avoid_: KV cache, session cache, context cache

**Prefix hit**:
A request that resumes from a cached prefix of its prompt instead of starting cold. One that shares too few tokens to reach a restore point is a miss.

**Restore point**:
A position a prefix can be resumed from, because a GDP checkpoint of it is kept. A prefix hit resumes from the latest one not beyond the shared prefix.

**Tail recompute**:
The tokens between the restore point and the end of the prompt, which must be prefilled again.

**RAM tier**:
The part of the prefix cache in RAM that keeps what slots lose when they are reused or rewound: KV strips, each once for all the conversations that share it, and GDP checkpoints, within a byte budget.
_Avoid_: host tier, L2 cache, swap space, KV offload

**SSD prefix cache**:
The persistent part of the prefix cache: prefix nodes kept on SSD so that a token prefix can be resumed after the process restarts.
_Avoid_: disk cache, SSD cache, L2 cache, persistent KV cache

**Prefix node**:
The saved state of one position of one token prefix, on the checkpoint grid or directly before the last token of a prompt: its KV strip and, where the position is a restore point, its GDP checkpoint.
_Avoid_: cache entry, page, tree node

**KV strip**:
The KV rows and indexer keys of the 64 positions between two consecutive checkpoint-grid positions, for every DSA mixer and the MTP drafter; fewer than 64 where a prompt ends between the two.
_Avoid_: KV block (a block is a model block), KV page, chunk

**Prefix key**:
The name of a prefix node: a digest of its namespace and of the token prefix up to its position.
_Avoid_: hash, cache key

**Namespace**:
Everything besides the token prefix that the bytes of a slot depend on — artifact, state geometry, backend, build and router configuration — reduced to one digest.
_Avoid_: cache version, model key

**Spill**:
Copying the prefix nodes of a finished request from its slot to the SSD prefix cache.
_Avoid_: flush, persist, write-back, checkpoint (as a verb)

**SSD restore**:
Resuming a request from prefix nodes of the SSD prefix cache instead of from a slot.
_Avoid_: disk hit, L2 hit, reload

**Log segment**:
One append-only file of the SSD prefix cache, holding the records of prefix nodes.
_Avoid_: section (that is a range of an artifact), data file, shard

**Manifest**:
The file that names every live record of the SSD prefix cache; a record it does not name does not exist.
_Avoid_: index (the index is its in-RAM form), journal, catalog

---

## Serving

**FIFO queue**:
The ordered list of accepted requests waiting for a free slot.
_Avoid_: scheduler, batcher

**Active request**:
A request the engine has admitted and not finished: it prefills, decodes, or waits for a prefix that another one is reading. There are up to `--max-concurrency` at once.

**Reasoning**:
Text the model emits between `[THINK]` and `[/THINK]`, returned separately from content.
_Avoid_: thinking (in field names), chain of thought

**Tool call**:
A function invocation the model emits as `[TOOL_CALLS]name[ARGS]{json}`, returned as a structured object.

**Tekken**:
The model's tokenizer: a byte-pair encoding over 261,144 byte-string tokens plus 1,000 special tokens.

---

## Verification

**Baseline**:
vLLM at commit `f3884eb` serving the same model with W25 routed experts, as measured on Spark A.
_Avoid_: production, vLLM (unqualified), the old stack

**Parity**:
Agreement, within a stated tolerance, between sparkplug and a reference on the same inputs.

**Kernel parity**:
Parity between the CUDA backend and the reference backend for one kernel family.

**Shadow backend**:
The backend that runs every launcher call on the CUDA backend and on the reference backend over the same memory and judges each output against its tolerance; the instrument of kernel parity on real tensors, never a serving path.
_Avoid_: dual backend, compare mode

**Model parity**:
Parity between sparkplug's exact decode and the baseline's logits on teacher-forced token sequences.

**Quality parity**:
Task accuracy that is statistically indistinguishable from the baseline on the agreed suites.

**Gate**:
A numbered, measurable pass/fail criterion that a milestone must meet to exit.
_Avoid_: goal, target (targets are aspirations; gates are binding)

**`[MEASURED]`**:
A number read from a file or instrument on Spark A; always followed by its source.

**`[MEASURED-CPU]`**, **`[MEASURED-COMPILE]`**:
A measurement that needed no GPU: of a program or a test on the CPU of Spark A, or what the compiler says of a kernel (registers, spills, instructions). Neither is the time of a kernel.

**`[ESTIMATE]`**:
A projection derived from measured numbers; always followed by its derivation.

**`[ROOFLINE]`**:
An upper bound, not a projection: streamed bytes ÷ a stated bandwidth, with no launch cost, no exchange cost and no step residual ([ADR-012](ADRs/ADR-012-200tps-c1-roofline-and-rd-plan.md)).

**`[ASSUMPTION]`**:
A fact relied upon but read from no source and not yet measured.

**`[UNVERIFIED]`**:
A behaviour of the GB10 or CUDA that the design depends on and that could not be probed while this specification was written, because the GPU was busy.

**`[PUBLISHED]`**:
A fact read from a public document outside the project — a paper, vendor documentation, a public repository — and not checked on Spark A; always followed by its source.

---

## Version 2 (proposed)

Terms of [ADR-009](ADRs/ADR-009-tp2-connectx7-gpu-rdma.md) and
[ADR-010](ADRs/ADR-010-exl3-trellis-quantization.md). They bind once those records are accepted.

**TP = 2**:
Tensor parallelism over two ranks: Spark A and Spark B each compute half of every sublayer of one step and combine the halves at exchange points.
_Avoid_: cluster mode, distributed mode, multi-node

**Rank**:
One of the two engines of TP = 2. Rank 0, the leader, owns the HTTP server, the sampler and the prefix cache; rank 1, the follower, holds no request state the leader could not rebuild.
_Avoid_: node, worker, replica

**Rank view**:
The half of each tensor a rank reads, selected by geometry alone: a range of tiles for a row split, half of each tile's lines for a column split. Both ranks map the same artifact.
_Avoid_: shard, partition, half model

**Exchange point**:
A place in a step where the ranks combine their halves: an all-reduce of FP32 partial sums or a merge of candidates. A K = 2 step has 111.
_Avoid_: sync point, barrier

**Exchange window**:
The page-locked host memory of a rank that holds both banks of every exchange point, registered once with the network adapter and once with CUDA.
_Avoid_: shared buffer

**Bank**:
One of the two sets of send area, receive area and flag that an exchange point uses in turn, so that a message is read before its place is written again.
_Avoid_: buffer (alone), slot

**Rank-root order**:
The summation order in which every sum that a rank view cuts is formed as (rank 0's part) + (rank 1's part). TP = 2 always adds this way; a TP = 1 run that does so too has the same bits.
_Avoid_: tree reduction

**One-shot all-reduce**:
An all-reduce in which every rank writes its partial sum to every peer in one round and all ranks add in rank order.
_Avoid_: broadcast

**Trellis sequence**:
The 256 weights of one 16 × 16 sub-tile coded as one circular bit stream; each weight is read from a 16-bit window of it.
_Avoid_: sequence (alone), block, group

**Half-bit rate**:
The rate `h` of a trellis recipe in half-bits per weight: `exl3-2.5` is `h` = 5. The stored bpw is higher by the scales.
_Avoid_: bit width, precision

---

## Flagged ambiguities

- "layer" is banned without qualification: say **sublayer** (checkpoint numbering, 0–71) or **block** (runtime numbering, 0–39). The MTP drafter's block is "block 40" only in baseline logs; here it is the **MTP block**.
- "checkpoint" means the upstream SafeTensors distribution unless it is preceded by "GDP".
- "Q2" always refers to the LM-head screen format; the 2-bit codes of W25 are "W25 codes".
- "cache" alone is banned: say **prefix cache**, **SSD prefix cache**, **KV arena**, **page cache** or **L2 cache**.
- "segment" alone is banned: a range of an artifact is a **section**; a file of the SSD prefix cache is a **log segment**.
- "stream" alone means a CUDA stream in runtime text and a residual stream in model text; qualify it wherever both appear.
- "sequence" alone is a sequence of tokens; the unit of a trellis code is a **trellis sequence**, and its bits are a **bit stream**.
- "depth" is never used for K: `params.json` has `mtp.depth = 3` while the baseline and sparkplug run K = 2. A window that is not a chain is described by its longest path K and its node count N.
- "profile" alone is banned: say **runtime profile** (`--profile`, the `moe` or `dense` path), **kernel profile** (`bench --suite kernels`: time per kernel family; `--profile-kernels` is planned, not built) or **recipe** (the formats of the weights).

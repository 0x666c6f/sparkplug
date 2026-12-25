# ADR-007: High-precision telemetry, on by default from M0

**Status:** accepted (2026-12-21), amended (2026-12-22: step buckets as fine up to 150 ms, steps by
streams, K and draft source, traces over OTLP/HTTP with JSON where this ADR said gRPC, and a dashboard
and alert rules that a test holds to `/metrics`; 2026-12-24: what the engine did in each long pause of a
stream, how evenly streams write by how many there are, why the prefix cache did not save a prompt, and a live page
that `serve` mounts when it is told to)

sparkplug measures itself all the time, not only in a profiling build: every request and every step
is recorded with microsecond timestamps into a lock-free ring off the engine's hot path, aggregated
into fine-grained histograms, exported as Prometheus `/metrics`, and optionally written as a JSONL
flight record (`--trace-out`) or sent to an OpenTelemetry collector as traces. Telemetry is **enabled by
default from M0/M1**; the earlier plan deferred it to M3. Every number carries a **mode tag** —
`lossless_k0`, `speculative` or `lossy` — so that K = 0 lossless numbers are never mixed with
speculative or lossy ones.

## Context

- The gates are throughput and latency numbers ([SPEC.md](../SPEC.md) §10), and the plan's risks are
  numbers too: the 0.17 ms of step headroom at the best acceptance (§4.3), the 5.83 ms step residual of
  the baseline that nobody could decompose for lack of a per-step instrument `[STUDY §5]`.
- Spark A's trio benchmarks (Tracks 1–3) were decided on exact per-request figures — repeat versus
  continuation TTFT (369 → 234 ms), resident page cache (−22.06 GiB), 8K prefill time (+4.25 %), GSM8K
  answers (295 → 292) — that had to be re-derived by hand from logs.
- Multi-slot batching ([ADR-003](ADR-003-strict-c1-v1-fifo.md), revised) and the MTP concurrency
  policy make "what was measured" ambiguous unless every record says its batch size, its effective K
  and whether the configuration was exact.
- Streaming smoothness is a user-visible property that server-side means hide: one 50 ms stall in a
  stream of 9 ms gaps barely moves the mean but is the p99.

## Considered options

| Option | Why not |
|---|---|
| Telemetry as an M3 feature, a profiling build before that | M1/M2 tuning decisions would be made blind; a separate build measures a different binary. |
| `tracing` spans on the hot path | Allocation, formatting and subscriber dispatch per step; microseconds of jitter on a 9 ms step. |
| A mutex-protected metrics registry | A lock the engine thread can block on behind a scrape. |
| **Atomics + a lock-free span ring written by the engine thread; all formatting on reader threads** | Chosen. |

## Decision details

- **Clock and record.** `u64` microseconds since engine start. The engine thread pushes fixed 64-byte
  span records into `SpanRing` — a power-of-two ring with a per-entry sequence lock: one `fetch_add`
  and ten stores per record, never a lock, an allocation or a syscall. A slow reader loses the oldest
  records and counts them; the engine never waits. Budget: **< 0.5 % of a step** (45 µs of a 9 ms
  step); a record costs well under 1 µs (unit-tested bound: 5 µs).
- **Spans:** `submitted` (a request has come in: prompt tokens, `max_new_tokens`, K, and whether it
  streams, has a constraint, wants logprobs, ignores EOS), `queue_wait`, `restore` (prefix-cache lookup and restore, and the place the tokens came from), `prefill_chunk` (every pass:
  start, rows), `first_token`, `decode_step` (position, batch size, graph batch, K, rows, `n_emit`,
  `n_acc`, head rescore candidates, mode; the time in it that went to capturing a graph, and whether its stream
  had been left out for its client, where there is any), `batch_step` (the decode steps of one engine
  tick: B, graph batch, K), `finished` (from submit to end: how it ended, completion and cached tokens, KV bytes).
  `submitted` and `finished` are the first and the last span of every request that got an id, one that never ran
  included, so that a reader of the ring knows at any time which requests there are. (2026-12-23: a `decode_step` also
  says who proposed the drafts.)
- **Live counters** (`Telemetry::live`): tokens, prefill rows, routes and the positions the slots hold, for
  whoever turns them into rates while requests run. The engine's thread is their only writer, so an update
  is a load and a store on one cache line.
- **Exact per-request record** (`RequestRecord`, one per request, handed to the recorder over a channel
  before the client sees the end of its stream): queue wait; restore time; exact cached tokens, shared
  prefix and **cache outcome** (`miss`, `repeat` = the whole prompt was cached, `continuation` = a
  cached conversation is extended); why the rest of the prompt was read; every prefill chunk; TTFT; completion tokens; decode steps; step
  time and **ITL/TPOT p50/p95/p99/max** from exact order statistics (not buckets); MTP drafted and
  accepted per draft position (0–6: a window holds up to seven drafts); **`mean_a`** = tokens committed per decode step
  = `1 + mean accepted drafts` (exactly 1.0 at K = 0); head rescore candidates; KV bytes held; largest
  batch and effective K; the mode tag.
- **Mode tag.** `lossless_k0`: K = 0 with the recipe's reference numerics (the parity configuration).
  `speculative`: at least one step ran with K > 0, or carried the drafter (exact verification: the distribution is
  unchanged, the speed is not). `lossy`: an approximation beyond the recipe is enabled — router pruning more
  aggressive than `min_k 6 / cum_mass 0.90`, or a head screen with a margin below 10 or a cap below 512
  — and outputs may differ from the parity reference. Lossy dominates. The tag is in every span, every
  request record, `Event::Finished` timings, `run --json`, every `bench` pass and report, and the
  `sparkplug_requests_by_mode_total{mode}` counter.
- **Histograms** are fixed-bucket atomics. Step, ITL, TPOT and SSE-gap buckets (`STEP_BUCKETS_US`) are
  **100 µs wide to 1 ms, 500 µs to 15 ms, 1 ms to 40 ms, 2 ms to 100 ms and 10 ms to 150 ms**. From 5
  to 150 ms none is wider than a tenth of its lower bound, so a step that gets 10 % slower is always
  counted in another bucket, at one stream (18 ms) as at eight (44 to 59 ms). Request-scale latencies use
  `LATENCY_BUCKETS_US`, whose bounds include the Track 1 TTFTs (234 ms, 369 ms). TTFT is split by cache
  outcome.
- **Steps by shape.** The time of a step depends on what it ran, so a change of load moves
  `decode_step_seconds` as much as a slower kernel does. `decode_step_by_shape_seconds`,
  `draft_tokens_total` and `draft_tokens_accepted_total` are labelled with the slots that decoded in
  the step's tick (`streams`), the drafts in its program's window (`k`) and who proposed them
  (`source`: `none`, `mtp`, `lookup`, `prediction`, `forced`), the two counters also with the draft
  `position`. The engine names the source when it records the step (`Telemetry::step_from`): the shape
  cannot tell, because a window of host drafts looks like one of the MTP drafter's. A
  cell for each of the 640 shapes is allocated at start-up (0.6 MB); `/metrics` shows those that ran.
  The time is the program's: a tick can run several programs, and `batch_step_seconds` has their sum.
- **Client-side smoothness.** `GapTracker` records the gap between consecutive events of one stream —
  SSE events over HTTP, or `Tokens` events in-process — and reports p50/p95/p99/max. `sparkplug bench`
  reports it per pass next to engine-side ITL; the server exports `sparkplug_sse_event_gap_seconds`.
- **The cause of a pause.** The spans say what the engine did between two tokens of a stream, because its thread
  does one thing at a time. `Pauses` (`telemetry/pauses.rs`) keeps one sum per cause of the work done so far, and
  a gap is the difference of two such sums; it needs no search in the ring and a fixed amount of memory per
  stream. Three causes no span told: which tier a restore read, whether a step captured its graph, and whether a
  stream was left out because its client did not read. They went into free bits of the words that the spans carry
  already (`RestoreNote`, `StepNote`), so the engine writes no span more and no span is larger. The pauses are
  worked out by whoever reads the ring: the `/metrics` page when it is asked for, and `sparkplug-live` for the
  page of a request, the frame and the bottleneck answer. What is not covered by a span is `unknown`, a cause of
  its own. The definitions are in [API_AND_CLI.md](../API_AND_CLI.md) §6.8.
  - *Why not on the engine's thread,* where the same sums would cost an addition or two: the spans have it all, and
    work on that thread needs a reason. The price is that a server nobody scrapes for longer than the ring lasts
    misses pauses, which `stream_pause_spans_missed_total` counts.
- **Smoothness by number of streams.** `itl_seconds` mixes one stream with sixteen, and a mean time per token hides
  that drafts make text come in pieces. `Smoothness` (`telemetry/smooth.rs`) takes the same gaps as the pauses, by
  the reader and not by the engine, and keeps by five classes of streams: a histogram of the time between two pieces,
  the tokens in them, the longest gap of the last five minutes, and the tokens of the slowest stream ÷ those of the
  median one over ten seconds. Classes, because sixteen labels × 30 buckets are 500 series; `sparkplug-live` has
  exact percentiles for every number of streams over the last minute.
- **Why cached tokens were lost.** A lookup knows what is cached, not what was: a conversation that was evicted a minute
  ago and one that nobody ever had are both a miss. So the prefix cache notes a fingerprint of every strip of 64 tokens
  that its last holder gives up, with the place (`state/loss.rs`), and one of the text that ended within a strip. A
  lookup follows its prompt through the tree as before and then through the fingerprints. The lease carries the answer
  (`SlotLease::known`), the pool behind the SSD adds what the drive has or had, and the engine puts the split into the
  request's record and into free bits of the word that the `restore` span has already.
  - *Cost.* All of it is part of giving out a slot, none of a step: one hash per token of a strip that enters the tree,
    and one entry of a table per strip that leaves it. The tables have a fixed size, 4 MB each, and are made with the pool. The
    drive's is in the memory plan of `serve`, with the buffers of the SSD cache. With an SSD prefix cache, a request that
    has 64 tokens or more that are not in RAM walks the drive's index once more.
  - *What it cannot know.* The table forgets: an entry that another fingerprint has overwritten answers "perhaps". A
    later strip that is still noted answers for it, since its fingerprint is that of all before it too; without one
    the tokens are `unknown`. So is what follows a lost strip, because the strip that came next is not noted with it. After a
    restart nothing is known of what was lost before.
  - *A place, not a policy.* Retention hints decide which slot or restore point goes first, and nothing else about it. So a
    text whose hint ran out, or that made way for a kept one, has the reason of the place that gave it up last.
  - *A refused request counts for nothing.* It ends as `rejected`, also when it has run and found no memory or a constraint
    that allows no token. What it read stays cached: the same prompt sent again counts what it reads itself, no more.
  - *Less than a strip in common is no shared text.* Behind a chat template every prompt begins with the same few tokens,
    and each new conversation would count as one that had left a cached text there. So it is new text, unless a cached text
    has the second strip of the prompt too: then something of the same length has changed near the beginning, a date perhaps.
  - *Why no text.* The tokens of evicted prompts would answer better and be a second store of what users wrote. The
    fingerprints are salted per process, cannot be read back and never leave it.
- **Stability over hours.** A rate over a day says more about the traffic than about the server, so a period is compared
  only with periods of the same shape: the number of streams and the drafts in the window. `sparkplug-live`
  (`stability.rs`) sums up periods of ten minutes by shape and keeps three numbers of each: tokens ÷ time in the
  steps, and p50 and p99 of the pause between two pieces. A shape counts in a period if its steps took ten seconds of it.
  The frame has, for the eight shapes with the most periods, the first period, the latest, the change between them and the
  spread. *How far back:* the first period stays for as long as the server runs, the others for 24 hours, and a restart
  begins anew. The history that the page draws (600 seconds, 1,440 minutes) mixes the shapes and could not answer this.
  `/metrics` needs nothing new: the time by shape and the pause by streams are there, and Prometheus looks back as far as
  it keeps its data.
- **Prometheus `/metrics`**, on by default, carries every histogram and counter, state-pool gauges
  (KV used / reserved, GDP rings, checkpoints, leased slots), unified-memory figures from
  `/proc/meminfo` (total, available, page cache, dirty, anonymous, committed, swap used) and the HTTP connection
  counters (`TCP_NODELAY` applied). Names: [API_AND_CLI.md](../API_AND_CLI.md) §6.8.
- **Dashboard and alerts** (`deploy/observability`): a Grafana dashboard and Prometheus alert rules. A
  renamed series would leave an empty panel and an alert that never fires, so a test runs a server and
  checks every query against its page: that the series, labels and label values exist, that `rate` gets a
  counter, and that the two sides of an operator can match (`sparkplug-server`, `tests/metrics.rs`).
- **The live page** (`serve --dashboard`, crates `sparkplug-live` and `sparkplug-dashboard`; routes and refusals in
  [API_AND_CLI.md](../API_AND_CLI.md) §6.15). One thread reads the span ring, the `/metrics` page and `/proc`, as any other reader
  does, and works out the figures; the engine's thread writes nothing new and waits for nobody.
  - *Off by default.* The page stood as a library for a while because its overhead beside steps on the GPU was not measured. It still is
    not, and the limits of its warnings are estimates. So a server has it only if it is asked for, and otherwise not a route, a
    thread or an allocation of it. A default of "on" needs that measurement first.
    What it takes of the CPU is known: with an engine that only writes the records of 150 steps a second for 16 streams, 0.2 % of one
    CPU while nobody looks and 1.3 % with eight viewers, who add 8 MiB `[MEASURED-CPU]`.
  - *This machine only.* `--host 0.0.0.0` is said for the API, by people who may not think of a page. So reaching the page from
    elsewhere takes words of its own, `--dashboard-allow-other-machines`. Whoever asks is told by the connection, not by a header, and a
    server that cannot tell refuses. A key is not required with it, but its absence is logged: a proxy in front may have its own.
  - *Websites.* The browser of whoever sits at the machine is on the machine. `Host` stops a name that was pointed here
    (DNS rebinding), `Sec-Fetch-Site` and `Origin` stop the rest, and no answer has a header that would let another site read it.
  - *Viewers wait, never the server.* A frame takes the place of the one before, events go into a ring, and both are bounded. The page
    is asked on a blocking thread, one question at a time, because putting a snapshot together takes longer than a thread that
    serves the API should be away. A server that stops waits for the answers of the API, but the page's connections are closed
    a quarter of a second after its last word.
  - *Not built.* A bundle at a fault: the server ends, and what it knew goes with it. The watch for an output that repeats itself:
    it would have to see the tokens of every stream.
- **Memory, the self-check and the prefix cache over weeks.** `sparkplug_process_memory_bytes{kind}` is the
  server's own memory (committed, anonymous, file, swap), read when the page is asked for;
  `sparkplug_memory_plan_bytes{part}` is what it said at the start that it would take. Gate G-S1 compares the
  two. On a GPU the plan is taken in one piece at the start, so growth means a leak, in the process or, on the
  device, in the machine's available memory. The captured step graphs are no leak: they come as new shapes of a step
  run, `sparkplug_step_graphs` counts them, and `sparkplug_step_graph_host_bytes` is an estimate of the process's memory
  that they take. With `--on-demand-kv` the KV rows and indexer keys of the slots are
  the exception: `sparkplug_memory_plan_on_demand_bytes` is the part of the plan that the start only reserves,
  `sparkplug_kv_on_demand_reserved_bytes` and `sparkplug_kv_on_demand_mapped_bytes` are the address space the
  device holds for it and the memory mapped behind it now, and `sparkplug_kv_out_of_memory_total` counts the
  requests that found none and ended alone. With `--kv-pool` the plan is taken whole, and `sparkplug_kv_pool_*`
  says what is in the pool. With no request running every page in use is one of an idle conversation: `pages_used`
  is `pages_idle`, and a page that was lost would show as the difference. `sparkplug_self_checks_total{result}` and
  the time of the last pass
  say whether the server still gives the known answers. They are on the page without known answers too, as zeros:
  an alert has to be able to tell "never checked" from "no such series".
- **JSONL flight recorder** (`--trace-out FILE` on `run`, `serve` and `bench`): a reader thread drains
  the ring every 2 ms and writes one JSON object per line — a `meta` header (clock, epoch), `span`
  lines, `request` lines and an `end` trailer with lost/dropped counts. A reader ignores a line, a kind
  of span or a field it does not know: later versions add some. The engine never formats or writes.
- **Traces over OTLP** (`--otlp-endpoint HOST:PORT`, crate `sparkplug-otlp`), off unless given. Each
  finished request is one trace, sent to that collector as **OTLP over HTTP with JSON**.
  - *Why not gRPC,* as this ADR first said: it takes HTTP/2 and protobuf, and neither a protobuf nor an
    OpenTelemetry crate is in the lock file or the offline registry. The JSON encoding is part of the
    same protocol and is one `POST` that `std` can send.
  - *Shape.* `generate` (submit to the end of the request) holds `queue_wait`, `restore`, every
    `prefill_chunk`, `first_token` and `decode`, which holds the `decode_step`s. Attributes have the
    names of the flight record behind `sparkplug.`; a test holds the two together. `gen_ai.usage.*` is
    not set: OpenTelemetry defines it for the client's span, and a tool that adds up the tokens of a
    trace would count them twice. `batch_step` is left out, because a tick belongs to every request in
    it. Of an answer of more than 128 steps the 128 slowest are exported and `decode` says how many
    there were; the flight record has them all.
  - *The caller's trace.* A `traceparent` header makes `generate` a child of the caller's span. When the
    caller does not sample, neither does sparkplug; a malformed header, or two, count as none. The thread
    that submits the request writes the context into the span ring, so the flight record has it too.
    `tracestate` is not read: sparkplug makes no calls it would have to hand it to.
  - *Never in the engine's way.* The exporter reads the ring and a bounded channel of request records;
    the engine drops a record rather than wait for room. One thread builds the traces and another talks
    to the collector, with a queue of 16 MiB between them that drops the oldest. An attempt ends after
    10 s, waits grow from 1 to 30 s, and a trace is given up after 5 minutes. Tests run an engine against
    a collector that hangs, one that reads nothing and one that is not there.
    `trace_export_spans_total{result}` and `trace_export_failures_total` count what became of the spans.
    (2026-12-23: traces that wait go out together, in requests of at most 1 MiB that grow no faster than twofold
    from one that was taken to the next. A shared request that is not taken is taken apart again, so that no trace
    is lost for the company it was in. A collector that names a wait gets it, from 100 ms to 5 minutes.)
  - *Metrics stay on `/metrics`.* This ADR first had them sent over OTLP as well. A collector can scrape
    the Prometheus text; a second way out for the same numbers would only have to be kept equal to it.
  - *Plain HTTP only.* `https://` is refused with a pointer to a collector on the same machine.
- **GPU and kernel instrumentation (M1–M3, not built).** NVTX ranges are to be compiled in by default around every
  launcher (`K01`–`K14`), every graph launch and every engine phase; with no profiler attached NVTX
  calls are no-ops (zero overhead when detached). `--profile-kernels` is to record CUDA events around each
  launch in eager mode — and around per-kernel-family subgraphs of a profiling capture in graph mode —
  and to report a µs breakdown per kernel family `K01`–`K14` and per layer, into the same records. As built,
  `bench --suite kernels` and `SPARKPLUG_KERNEL_TRACE=1` time the launches, with a sync after each
  ([ARCHITECTURE.md](../ARCHITECTURE.md) §10).
- **Off switch.** `--no-telemetry` disables recording (the histograms stay empty, the ring is not
  written); it exists for A/B overhead measurement, not as a recommended setting.

## Consequences

- Every gate number can be re-derived from the flight record of the run that produced it, with its
  mode, batch size and cache outcome.
- The overhead is bounded and tested; a regression shows up as a failing unit test before it shows up
  as a slower step.
- Quantiles in `/metrics` are histogram estimates; exact quantiles are per request (records, `bench`).
- Records lost by a slow reader are counted, not hidden.
- M0 implements the core (`sparkplug-core::telemetry`), the engine wiring, `/metrics`, `--trace-out`
  and `bench --suite decode` on the reference backend; NVTX and `--profile-kernels` were planned for M1 and
  are not built. Traces came with `sparkplug-otlp`.

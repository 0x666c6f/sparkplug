# W4 serve notes

Branch `feat/w4-serve-p0-p1-fixes`, started from `feat/w3-full-integration` at `b4a27b1`. Written on
2026-12-22. It merges `main` at `537703c` and fixes six findings of the code review of 2026-12-21: P0-1,
P0-2, P1-1, P1-2, P1-4 and P1-5. Everything here was built, tested and measured on the CPU, with the
reference backend and the tiny fixture; the GPU was not used. The commit messages say what was done and
why. This file has the numbers, what the device still has to show, and what is open.

## 1. What changed

| Finding | Commit | Before | Now |
|---|---|---|---|
| P0-2 | `2fd7a35` | `main` and w3 merged into a test build that did not compile | merged ([W3_INTEGRATION_NOTES.md](W3_INTEGRATION_NOTES.md) §4) |
| P0-1 | `b3a5a33` | the shipped unit sets `SPARKPLUG_WARMUP=1`, and `serve` exited 2 on it | boolean variables take 1 and 0; `sparkplug-cli/tests/deploy.rs` runs the unit and its environment example against the real binary |
| P1-1, P1-2 | `30d58f4` | after a device fault the server stayed up and answered 500; after an engine panic `/healthz` said ready and requests hung | either ends the process with exit code 9, which the unit restarts; until then `/healthz` and `/health` answer 503 |
| P1-4 | `af2c76c`, `6c80791` | between two tokens of a stream, a pass of up to 8,192 rows for every request with a prompt to read | one pass of at most 1,024 rows (`--interleaved-prefill-rows`), or a few short prompts that take no longer |
| P1-5 | `af2c76c` | 16 requests at once on 8 slots and a queue of 8: seven 429s | none: a request is refused when there is one for every slot and `--queue-capacity` more |

**One bug the review does not list**, fixed in `30d58f4`: the head that ends a prefill had no control
block, so K13 could not raise a numeric fault for the first token. A one-token request over logits that
are not numbers "succeeded" with token 0, and so did the warm-up step of the unit.

`cargo test --workspace` passes 1256 tests, 0 failed, 0 ignored (1219 after the merge). The review counts
1,234 because its rehearsal also merged `feat/w3-eagle3-hf-loader`, which has 15 more; that branch is not
in here.

## 2. Numbers

`sparkplug serve --max-context 16384`, all else at its default, at `30d58f4` and with the new scheduler:

| CPU, tiny fixture | `30d58f4` | now |
|---|---:|---:|
| prod-bench at c16 | exit 1, seven 429s | exit 0, none |
| a stream beside seven prompts of 1,705 tokens: longest wait between two of its steps | 2,124 ms (7 passes, 11,935 rows) | 169 ms (1 pass, 1,024 rows) |
| the same: until all seven are answered | 2.28 s | 2.32 s |

They show the schedule, not the speed of the device. The opposite case is a burst of prompts that are
cached but for a row or two: there the steps between the prompts cost more than the prompts. The device's
costs are in [M2_NOTES.md](M2_NOTES.md) §10 at `537703c`: 40 ms from such a prompt to its first token, 14.9 ms for a
K = 0 step. With the passes and steps the engine ran on the CPU before the last first token (in the first
column: one step, then a pass for everyone) they give:

| Last first token of a warm burst `[ESTIMATE]` | a pass for everyone, every tick | one pass a tick | as built |
|---|---:|---:|---:|
| c8 | 340 ms (measured: p95 342 ms) | 736 ms | 424 ms |
| c16 | 660 ms | 2.4 s | 0.9 s |

The middle column is what the review proposes and `af2c76c` did. It is why short prompts share a tick
([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)).

## 3. Owed on the device

- **The CUDA build and its suite.** `crates/sparkplug-cuda` is `main`'s, byte for byte, and the gated code
  type-checks against the changed engine (`SPARKPLUG_CUDA_CHECK_ONLY=1`). Nothing was compiled by `nvcc`
  or run. Device tests of a later tree with these changes have run on a GB10 since
  ([W3_INTEGRATION_NOTES.md](W3_INTEGRATION_NOTES.md) §4).
- **K13 at the end of a prefill** now gets the control block. By its source (`k13_head.cu`) that is one
  more launch, the scan for logits that are not finite, and changes no logit. G-X1 would show it. Since c4dafdd a
  prefill has no head: the first token comes from a decode step.
- **A pass of 1,024 rows.** Its cost is an estimate, 0.4 s. K07 runs the same kernel for it as for the gates'
  prompts (`k_expert_gemm`, from 9 rows on). `serve --max-prefill-rows 1024` reads a lone prompt in
  such passes: its TTFT against the default's gives the cost of one. `--interleaved-prefill-rows` is the
  knob.
- **Short prompts in one tick.** `prod-bench decode --concurrency 1,4,8,16`: TTFT p50 and p95 against §10
  of the M2 notes at `537703c` (c4 116 and 180 ms, c8 219 and 342 ms). If ticks get too long, raise `PASS_ROWS`
  (`engine/prefill.rs`), the 192 rows a pass counts for itself. Since 3959f9b short prompts share one pass, which
  `--interleaved-prefill-rows` bounds, and `PASS_ROWS` only says from where on a shared prefix is worth waiting for.
- **Several slots in the device suite.** Its tests run one request at a time; c4 and c8 have only been run
  by prod-bench, on 2762403. The suite has more by now: `tests/batch.rs` holds the kernels to step programs of up to
  sixteen entries, and one test of `tests/e2e.rs` runs four requests side by side.
- **The unit under systemd**: a start, a stop, and a restart after exit code 9. (Done in W7 on the CPU, as a
  unit of a user: [OPS_DEPLOY.md](OPS_DEPLOY.md) §6.)

## 4. Open

- Findings of the review that bear on the server and are not fixed here: P1-3 (from three streams on
  nothing is batched and drafts are off, so they share the rate of one) and P2-1 to P2-8. All are fixed since: one step
  program takes up to sixteen streams, with as many drafts as pay ([ADR-003](ADRs/ADR-003-strict-c1-v1-fifo.md)),
  P2-1 is 9ca1db7, and P2-2 to P2-8 are in [W5_SERVE_NOTES.md](W5_SERVE_NOTES.md) §1.
- The prefix cache is searched when a request is admitted, so requests that arrive together with one long
  document read it once each, as they did before: five of them beside a stream read 1,711 rows each.
  Prompts are now read one after the other, so a search at a request's first turn would find what the one
  before it left. Since d27fdcd one of them reads the part they share, and the others wait for it.

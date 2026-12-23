# W5 serve notes

Branch `feat/w5-serve-p2-hardening`, started from `feat/w4-serve-p0-p1-fixes` at `914462b`. Written on
2026-12-22. It fixes the P2 findings of the code review of 2026-12-21 on the server, the drain, the
readiness probe and the SSD prefix cache, and adds tests of all that under load. It changes
`sparkplug-server`, `sparkplug-cli`, `sparkplug-ssd-cache`, `deploy/` and `docs/`, no other crate, and one
line of the workspace's `Cargo.toml`: `socket2`, which tokio already brought. Everything here was built,
tested and measured on the CPU, with the reference backend and the tiny fixture; the GPU was not used. The
commit messages say what was done and why. This file has the numbers, what clients and operators will
notice, and what is open.

## 1. What changed

| Finding | Commit | Before | Now |
|---|---|---|---|
| P2-2 | `8acbc45`, `149470d` | a stream nobody read was queued without limit and kept its slot to the end | cancelled when its client has taken nothing for `--client-timeout`, or is 8 MiB behind |
| P2-3 | `777ac25` | who connected during a drain waited until its end and was then reset | answered: 503, and `Connection: close` |
| P2-4 | `7cf2769` | a stream kept every log-probability it had sent | keeps what is not sent yet |
| P2-5 | `8acbc45` | a client that left was not noticed if a byte followed its request | noticed, whatever it sent |
| P2-6 | `517fec5` | three kinds of answers were refused as history | accepted |
| P2-7 | `c56fae3` | `tool_calls` came back where none were allowed | the answer ends where the call begins |
| P2-8 | `f4f36eb` | the server started on settings that made it refuse every request | exit code 2 or 6 before the artifact is read |
| P2-10 | `8938e23` | a large body held up a worker of the runtime, a hopeless prompt was tokenised first | read on the blocking pool; refused by its length |
| P2-20 | `30d58f4` (W4) | the probe polled for 290 s after the server had died | it was fixed already; `ab42e21` adds a test with a server that dies while the probe waits |
| P2-22 | `381f392` | a clean restart could lose committed entries | it loses none |
| P2-23 | `a4b4957` | a manifest that could not be read emptied the cache | the open fails and deletes nothing |

| CPU, test profile | Before | Now |
|---|---:|---:|
| memory a stream with `top_logprobs: 20` keeps per token | 7,095 B | 1.4 B |
| a 31 MiB prompt: how long a worker of the runtime stands still | 1,042–1,137 ms | 2.2–2.6 ms |
| random conversations in which the server refused an answer of its own | 1,355 of 1,500 | 0 of 30,000 |
| random SSD cache histories that lost a committed entry | 2,033 of 60,000 | 0 of 60,000 |

`cargo test --workspace` passes 1303 tests, 0 failed, 0 ignored (1256 before).

## 2. What clients and operators will notice

- **A client that does not read loses its request after 30 s**, and its connection is reset. New are
  `--client-timeout` (0 waits for ever) and `sparkplug_streams_stalled_total`. The time counts from when the
  client has no room left, not from its last read.
- **`tool_choice: "none"`, or no tools at all**: an answer in which the model begins a call ends there, with
  `finish_reason: "stop"`. The request's line in the log says `cut="tool_call"`.
- **A function's name** comes without the whitespace around it. A call without a name is dropped.
- **Log-probabilities of tokens without text** come in a chunk with an empty `delta` after 64 such tokens.
- **A prompt that is refused by its length alone** gets "prompt is at least N tokens", not the exact number.
- **While the server drains**, the requests it refuses count in `requests_total{outcome="rejected"}`.
- **More starts fail, with exit code 2**: an empty API key or one that no header can carry, a served name that
  is empty or has a space in it, a sampling default out of range, `--max-body-bytes` under 1 KiB,
  `--max-context` under 64. The unit does not restart after 2. An environment file with
  `SPARKPLUG_API_KEY=` has to lose that line.
- **The port is taken before the model is read**, so a conflict shows at once, with exit code 6. Whoever
  connects before the server is ready is refused, as before.

## 3. Under load

`sparkplug-server/tests/stress.rs` and `sparkplug-cli/tests/drain.rs` run at 4, 8 and 16 slots, over real
sockets: every slot taken by a client that stopped reading; conversations side by side on the prefix cache,
with `/metrics` held against the usage the clients were sent and every answer against the one from an empty
cache; two clients for each slot of every kind until the server drains; and the binary under SIGTERM with a
full queue, with time to finish and without. `stress.rs` found the gap that `149470d` closes: at the pace of
a model the kernel gives up a stalled client before the server does, and such a stream was not counted.

They take 5 s and 3 s. Faults put in on purpose, which they find: a refusal or an ending counted wrongly, no
client timeout, a cached prefix restored without its KV rows or without its recurrent state.

On a machine that is short of memory a process stands still for seconds now and then, and a client that
reads is then as silent as one that does not. A test whose clients have to read in time is therefore run
again if it failed while its process stood still. It says so in its output.

## 4. Merging

As the branches were on 2026-12-22:

- **`feat/w5-ssd-cache` fixes P2-22 and P2-23 as well** (`3847c08`, `c9b4a2b`), in the same way, and builds on
  that. The two conflict in five files of `sparkplug-ssd-cache/src`: `index.rs`, `os.rs`, `vfs.rs`,
  `store/recover.rs` and `store/tests.rs`. Take that branch's five and keep `tests/histories.rs` from here:
  it compiles there and passes, 20,000 histories without a loss.
- **`feat/w5-ci-docs`** conflicts in the table of flags in `API_AND_CLI.md`. The rows of
  `--default-temperature`, `--max-body-bytes` and `--client-timeout` are this branch's.
- **`main`** conflicts in twelve files, and in the same twelve with `914462b`: nothing here adds to them.
- `feat/w5-spec-adaptive-batched` and `feat/w5-models-tokenizer-qwen4-muse` merge without a conflict.

## 5. Open

- **A client whose machine is gone** is given up by TCP keep-alive and the user timeout. The tests check
  that both are set and that the kernel gives up a client that does not read, all on one machine; nobody has
  pulled a cable.
- **The unit under systemd** is still untried, as after W4. (W7 has tried it on the CPU, as a unit of a user:
  [OPS_DEPLOY.md](OPS_DEPLOY.md) §6.)
- **Two servers that start at the same moment on one port** both read their model; the second fails when it
  starts to listen.
- The other P2 findings of the review: P2-1, P2-9, P2-11 to P2-19 and P2-21. Fixed since: P2-1 (9ca1db7), P2-11 and
  P2-12 (6451ae0), P2-13 (d17078e, 7f3d516), P2-14 (e533bd3, f42154b), P2-15 (1314424, fc8a9fd, b609e13), P2-16
  (171d820), P2-19 (690c7d6) and P2-21 (5dfe443).

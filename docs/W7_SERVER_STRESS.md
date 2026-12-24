# W7 server stress

Branch `feat/w7-server-stress`, started from `feat/w6-openai-parity` at `7bbaa52`. Written on 2026-12-22. It is
an audit of `sparkplug-server` with four, eight and sixteen clients at once: clients that leave, a server that
stops, a full queue, and requests that no client should send. It has the fixes that came of it, and a suite
that holds the server to all of that. It changes `crates/sparkplug-server/` and this file, nothing else.

Everything here was built, tested and measured on the CPU, with the reference backend, the tiny fixture and
scripted answers; the GPU was not used, and no model was changed. **[MEASURED-CPU]** marks what was measured
that way, in the test profile, on a machine with other builds running. **[ESTIMATE]** marks what was worked out
from such a number and not measured. The commit messages say what was done and why.

## 1. What changed

| Commit | Before | Now |
|---|---|---|
| **Clients that leave, or stop** | | |
| `69f4471` | a client that left while its large body was read was not noticed if so much as a line break followed the body; its request got a slot | noticed on every endpoint from the moment the request is there; nothing is submitted |
| `e52fb9c`, `16d6040` | half a request kept its connection for ever, and with it a server that wanted to stop; so did half of a second request that came along with a whole one | given up after `--client-timeout`, and one second after the server closes |
| `378469e` | a panic ended a stream like a whole one, only without `[DONE]`, and cut a plain request's connection; both counted as `cancelled` | the stream gets its error event, the plain request 500 `internal_error`; both count as `failed` |
| **The queue** | | |
| `d2533f9` | a client that came straight back after a stop string got 429 from its own last request, whose place the engine had not taken back yet | a place on its way back counts as free, for one request |
| `b09f96c` | two requests with `n: 24` took all slots and the whole queue: everybody else got 429 for as long as they ran | further choices take free slots, and at most half of the queue |
| `275757f`, `89f7f76` | a queued request waited as long as it took | `ServerConfig::queue_timeout` ends that with 503 `queue_timeout`; off by default |
| `69f4471` | large bodies were tokenised, up to a second of a core each, and then refused because the queue was full or a drain had begun | refused first |
| **A drain** | | |
| `aa6632f` | a request whose next choice came too late for a drain counted as `failed`: an ordinary restart looked like a fault | `cancelled`, like all that a drain ends |
| **Requests** | | |
| `2281ef9` | a tool's schema of 6 KB that refers to itself 256 times took 27 s of a runtime worker | read once per depth |
| `cbdc83f` | every answer of a request had its own copy of the stop strings, every prompt its own `logit_bias`; a long stop string was searched for in every piece of text | one copy, and no search for what is longer than the text |
| `93c9161` | `/tokenize` with `return_token_strs` built a value for each token before it wrote one | writes them as it goes |
| `44377ad` | with `echo`, `n` answers to a few long prompts repeated them without end: a body of 9 MB could ask for more than a gigabyte | the answers together repeat no more than `--max-body-bytes`, else 400 for `echo`; one answer to each text always fits |
| `813cfc7` | a body announced as too large was received up to the limit, or waited for | 413 at once, and no `100 Continue` for it |
| `94966b6` | `GET /v1/models/%ff` got a line of plain text from axum | 404 in the format of all errors |

| [MEASURED-CPU] | Before | Now |
|---|---:|---:|
| 16 clients, one request each at a time, stop strings, 8 slots and a queue of 8: refused with 429 | 1,026 of 1,600 | 0 of 1,600 |
| `serve` after its shutdown, with half a request on a connection | had not ended after 4 s | 0.35 s with a `client_timeout` of 0.4 s, 1 s without one |
| a schema with 256 references to itself | 26.7 s | 0.1 ms |
| 20,000 parameters of one type with 20,000 alternatives | 5.0 s | 6 ms |
| 2,000 tokens beside a stop string of 8 MiB | 36.2 s | under 10 ms |
| peak memory of a request with 1 MiB of `stop` and 1,024 prompts | 1,026 MiB | 3.2 MiB |
| the same with 50,000 biases | 400 MiB | 13.3 MiB |
| `/tokenize` with strings, peak memory for 1 MiB of text | 53 MiB | 27 MiB |

What follows from them:

- **[ESTIMATE]** `/tokenize` with strings at the default limit of 32 MiB: 53 and 27 times the length are
  1,700 MiB before and 860 MiB now, and up to four such bodies are read at a time.
- **[ESTIMATE]** A client that comes straight back to a full server waits for the engine's next tick. `main`
  measured 23.95 ms for a step with eight streams (`docs/M2_NOTES.md` at `3a718e6`), so that is about 24 ms, and
  more if the tick also reads a prompt. After ten seconds it is refused after all.
- **[ESTIMATE]** A request with `echo` takes 6.7 times the length of its answers at its peak, measured at 8 MB of
  them. With the new limit that is at most 215 MiB by default. Before, 9 MB of body could ask for 7 GB.

A token costs no more than before. With sixteen streams at once the whole process, the test's own clients and the
kernel included, takes 26 to 30 µs of CPU for each on every endpoint, before and now; the median of seven rounds in
turn is never higher now **[MEASURED-CPU]**.

## 2. What clients and operators will notice

- **New errors.** 408 `request_timeout`, for a request whose rest did not come within `--client-timeout`, and 503
  `queue_timeout`, if a limit is set. 408 and 413 say `Connection: close`, because the rest is not read.
- **500 `internal_error` instead of a broken connection** when a request meets a bug, and an error event in a
  stream. The panic's text is in the log and not in the answer. A stream that is cut short without such an event
  ends as a broken transfer, never like a whole one.
- **429 is said less often**, and for a body above 16 KiB sooner: before it is tokenised.
- **`n` and lists of prompts**: further choices of a request may start later than before if others are waiting.
- **`echo` with a large `n`** can be refused, see above. No request with one answer to each text is.
- **`requests_total`** counts a panic as `failed` and a choice that a drain does not let begin as `cancelled`. A
  client that leaves while it waits for a place counts as `rejected`. The engine's own counters of submitted and
  refused requests can be higher than the server's, which asks again while it waits.
- **Operators**: `serve` ends within a second of its shutdown, plus what the open answers take. Nothing on the
  command line has changed.
- **For those who write a `TokenSource`**: `ends_what_is_cancelled()` says whether a cancelled generation still
  gets its last event. The default is no, and then nobody waits for a place.

## 3. The suite

`tests/stress_concurrency.rs` runs the real engine with other words: a script says for each request what the
model says, step by step. So every answer is known beforehand to the last character, tool call and token, and a
word that went to the wrong client would show. All of it goes over real sockets, at 4, 8 and 16 slots.

| Test | What it does | [MEASURED-CPU] |
|---|---|---|
| `everybody_gets_their_own_answer` | 160 kinds of requests (2026-12-24: 170, with answers that are held to a `strict` tool or to JSON of a schema): the three endpoints, streamed and not, `n` up to 3, lists of prompts, tool calls in pieces, reasoning, budgets that end inside a character or a call, stop strings across steps, inside others, half begun | c4 and c8 320 answers in 4 to 6 s, c16 512 in 7 s |
| `those_who_leave_take_nothing_along` | half of the clients leave: before the answer, in its head, in words, thoughts, arguments, or with choices still waiting; by closing, by a reset, by hanging up, and with half a request behind | 92 leave, 60 of them amid an answer, beside 56 to 84 answers, in 1.4 to 2.4 s |
| `who_leaves_is_noticed_at_once` | the engine stands still with a stream in every slot and six requests in the queue. The six leave in every way there is, six others after them, and at last the streams: each is counted, and its place in the queue there for the next, before the engine moves again | 1 to 3 s |
| `a_drain_lets_every_stream_finish` | every slot has a stream in the middle of its answer, six requests wait, more come over new and old connections | c4 1 s, c16 4 s |
| `a_drain_without_time_tells_every_stream` | the same with no grace: each stream gets what was said and an error event, and no `[DONE]` | c4 1 s, c16 3 s |
| `a_server_that_closes_answers_what_it_was_asked` | `serve` closes without a drain: it lets nobody in, answers all it was asked, and ends after the last answer | c4 1 s, c16 4 s |
| `what_is_refused_harms_nobody` | 548 requests (2026-12-23: 549): broken JSON, impossible values, schemas that are none, bodies too long by length, in chunks and by a terabyte, chunks that are none, no HTTP at all | beside 137 answers, in 1.4 to 2.9 s |
| `a_request_that_is_nearly_right_is_answered_or_refused` | 4,320 full requests with a mistake or two, in the formats of three models | 1.5 to 2.8 s |
| three tests about places | the defaults are enough for sixteen clients; a place on its way back is for one request; two requests for many choices leave room for others | 0.3 to 4 s |

- **What the clients are told is held to three things**: the script, with the order of its parts; `/tokenize`, which
  counts a prompt without the engine; and what the engine says of its prompt, cached and submitted tokens. All of
  it is exact.
- **Nothing may be left** when a test ends: no slot or place in the queue, no connection, no task, no handle on
  the server's state; and every request is counted once, as what it was.
- **The drains do not depend on who is faster.** The engine stands still until it has every request, makes one step
  at a time until every client has seen its mark, and stands still again while the drain begins.
- **The dice fall the same way each time.** With other seeds, by hand: 4,168,000 such requests, no 5xx, no
  panic and no answer that was not well formed **[MEASURED-CPU]**.

**Does it notice anything?** The server was broken in 55 ways, one at a time: clients that leave are not noticed or
not counted, a drain says nothing or the wrong thing, usage counts one choice only, a stop string is matched
late, arguments go to the wrong call, and so on. The suite notices 49. Five more are in parts with tests of
their own, which notice them (`places.rs`, `calls.rs`, `http.rs`, `completions.rs`, `clients.rs`). The last one
changes nothing: it moves the release of held text to a place where none is held. Three gaps that this showed
are closed: whoever leaves while the engine stands still, `serve` that returns before the last answer is out,
and the order of the parts of an answer.

## 4. Merging

- **No other branch gets a conflict from these commits.** Fourteen were tried with `git merge-tree`, `main` and
  `feat/w6-0-integration` among them: each is in conflict in the same files as with the parity branch alone.
- **`feat/w6-0-integration`** (`7d7680f`) has one, in `docs/M3_SERVER_NOTES.md`, where both sides added a part and
  both parts stay. A trial merge there passes clippy and all 306 tests of this crate, and the command line builds,
  although the engine of that branch makes the first token in a decode step and restores a prompt up to its last
  token.
- `ServerConfig` has a new field, `queue_timeout`, and `TokenSource` a new method with a default. Whoever writes
  a `ServerConfig` in full must add the field; the command line does not, and builds as it is.

## 5. Open

- **`queue_timeout` has a flag now**, `sparkplug serve --queue-timeout SECONDS` (0, the default, leaves it off).
- **What hyper refuses itself** (no HTTP, a head that is too long) gets its status with an empty body.
- **A client that sends a byte now and then** is waited for: `--client-timeout` counts from the last one. Each
  such connection costs little, but nothing limits their number.
- **Bodies on their way in** are limited one by one and not together: a hundred clients that each send
  32 MiB fill 3.4 GB of memory **[ESTIMATE]**. (2026-12-23: together too, since `bd29c99`. They share room for four
  bodies of `--max-body-bytes`, beside the first 16 KiB of each and what hyper has read ahead for each connection. A
  body that finds none waits, unread, until others have been read. One at a time goes on without room, and gets 408
  if its rest takes longer than `--client-timeout`, or half a minute if there is none. 48 bodies of 1 MiB at the same
  time took 97 MiB before, and take 15 MiB now.)
- **A body takes up to 43 times its length while it is read**, if it is all numbers of one digit or tiny objects; a
  long text takes 8 times **[MEASURED-CPU]**, with 8 MiB. Four large ones are read at a time, so the default limit
  of 32 MiB allows 5.7 GB at worst **[ESTIMATE]**. A lower `--max-body-bytes` lowers it in proportion.
- **A call that the budget cuts** ends with `finish_reason: "tool_calls"` in a chat, as the M3 notes decided. A
  response says `incomplete`. (2026-12-23: in a chat an answer that is held to a format or to strict tools ends with
  `length` then.)

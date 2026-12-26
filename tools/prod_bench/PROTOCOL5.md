# Comparing Sparkplug with SparkModelBench

Use this adapter with a trusted, separate [Protocol 5 checkout](https://github.com/Enntity/sparkmodelbench/tree/37fb27adbbcf37410f4f4c4a93aefc220f0ef0f3).
The suite is AGPL-3.0-only. Keep it, both submodules, the corpus and generated receipts
outside this Apache repository. The adapter starts no server, selects no device, pulls
no images and publishes nothing. Only `smoke --execute` and `full --execute` send
requests. Either can consume real GPU resources on an existing endpoint. Arrange
exclusive access first. Use a disposable local endpoint with no authentication.
The client drops proxy settings and OpenAI environment variables. The adapter
never imports the suite. Full runs start the pinned `run.py` CLI as a subprocess.
For smoke and replay, a separate Python process calls the pinned entry points
that have no standalone CLI. Only files, arguments, standard streams and exit
codes cross that boundary.

## Offline setup

Use Python 3.10+ and Git. Run these commands from the Sparkplug root with a new sibling directory.

```sh
suite=../sparkmodelbench
git clone https://github.com/Enntity/sparkmodelbench.git "$suite"
git -C "$suite" checkout --detach 37fb27adbbcf37410f4f4c4a93aefc220f0ef0f3
git -C "$suite" submodule update --init --recursive
p=tools/prod_bench/protocol5.py
python3 -IB "$p" check --suite "$suite"
python3 -EsB tools/prod_bench/test_protocol5.py -v
```

After checkout, these last two commands work offline. The existing CI tools stage
discovers the unit tests without the external checkout or Docker. The pin check
requires clean Git trees at the suite and both gitlinks in [protocol5.json](protocol5.json).
It checks the protocol and corpus hashes before collecting or verifying evidence.

## Identify the build

Start with `upstream/rigmark/metadata.example.json` from the external suite. Keep
the completed metadata outside either source tree. No secrets in flags or paths.
Record the actual settings, including any precision changes, scheduler, client placement,
clock limits, co-tenants, thinking defaults, draft settings, cache policy and server image.
The server alias supplied to `--model` may differ from the checkpoint name in metadata.

* Record `source` as `live`, `engine_revision` and `model_revision` as full commit
  IDs, and `binary_sha256`, `artifact_sha256`, `tokenizer_sha256` as lowercase
  SHA-256 of the server binary, converted artifact and exact tokenizer file.
* Give `clock_policy`, `flags` (complete sanitized invocation), `k_policy` (`auto`
  or `fixed`), integer `mtp_k`, `slots`, `max_concurrency` and effective
  `context_limit`. Use the reported capacity after rounding. Keep `quantisation`
  and `kv_cache_dtype` explicit.
* For the separate public baseline use `model` = `mistralai/NemoChonk-Nano-95B-A7B-Preview`,
  `quantisation` = `mxfp4` and `baseline` = `public-first44800`.
  [Convert](../../README.md) with `--recipe mxfp4 --shortlist-first 44800 --reproducible`.
  Verify the artifact's first 44,800 IDs (0 through 44,799, including specials)
  against `prefix_ids_le_blake3` in the manifest and record the observed value as
  `shortlist_ids_le_blake3`. Preserve the conversion receipt. Historical measurements
  used a different, unpublished list. Never pool them.
* Full also needs `quality_image` from the local Docker image ID, including `sha256:`.
  Prepare that image separately as described upstream. Check its source and run
  generated code only in an isolated environment. The adapter checks the image
  before sending a full trial and against each task receipt.
* For a synthetic CPU smoke only, use `source` = `synthetic`, a distinct `baseline`,
  `fixture_artifact_blake3` and `tokenizer_source_sha256` in place of the live
  artifact and tokenizer digests. Keep the executable digest and other settings.
  These fields are declarations. Independently verify them against the running
  package. No local parser authenticates the server.

## Two separate runs

Use only the command appropriate to the authorized slot. Each requires a fresh
output path and an already running server. Keep smoke traffic out of the measured
session, including its prefix cache. Replaying a receipt makes no endpoint calls.

```sh
python3 -IB "$p" smoke --suite "$suite" --out ../smoke-new --execute \
  --base-url http://127.0.0.1:8000 --model nemochonk-nano --metadata ../smoke.json
python3 -IB "$p" verify --suite "$suite" --out ../smoke-new
```

Smoke uses the first frozen short chunk through upstream fidelity with echo, logprobs
1, temperature 0 and **one** output token. It then uses RigMark for one exact 8,192-ID
cold/immediate-replay pair with eight output tokens each. Allow at least 8,200
tokens. Smoke is a compatibility check only.

```sh
python3 -IB "$p" full --suite "$suite" --out ../trial-new --execute \
  --base-url http://127.0.0.1:8000 --model nemochonk-nano --metadata ../appliance.json
python3 -IB "$p" verify --suite "$suite" --out ../trial-new
```

Full uses upstream `run.py` with a fresh random trial, comparison ID
`sparkmodelbench-v1`, low effort, all six default lanes and explicit concurrency.
This local coverage check requires all depths, at least 262,152 effective tokens and
eight concurrent slots. A smaller capacity can have an upstream context exemption
but cannot complete this comparison. Verify memory headroom independently.

| Lane | Evidence required |
| --- | --- |
| Decode | Five varied prompts each for code, prose and structured output, T=0, cap 8,192. Replay upstream requests and completion gates. |
| Prefill | Three pairs at each of 8,192 / 32,768 / 65,536 / 131,072 / 262,144 IDs. Match request bytes, counters and per-pair salt. |
| Staggered C4 | Four distinct roughly 16K inputs starting a second apart, 400 outputs per stream, one warm-up then three measured rounds. |
| Concurrency | C1/2/4/8, three rounds, 256 output budget per stream. Use actual completions divided by end-to-end wall time including prefill. |
| Quality | Twelve tasks, 300 seconds per task, 16,384 tokens per response. Keep grading failures distinct from unfinished conversations. |
| Fidelity | All 46 short chunks and the contiguous 32K document, teacher-forced prompt scores, first 32 positions excluded per input. |
| Needles | 24 two-hop lookups through 128K, including completed wrong answers. |

Use upstream's optional capability supplement on the identical build and original
`official/result.json` in a separate directory. Keep preview results unscored and
separate. No c16, hardware throughput or internal parity result substitutes for a lane.

## How to read the output

The pinned client and its graders own the measurements. Each collecting process
installs the HTTP recorder and writes a readiness marker before starting its CLI.
A private temporary launcher on the child's PATH covers the Quality subprocess.
Use an output path without a colon. The recorder saves body bytes, including streamed
events, and HTTP metadata in `transport/` per exchange. It records the request
before dispatch and retains partial evidence on errors. These are HTTP bodies,
excluding TCP and HTTP chunk framing. The recorder writes during collection and
drains the response after the client's last event. Disclose this observer and client
placement. Its overhead has not been measured.

The adapter compares raw files against receipts. It invokes the pinned decode
validator in a separate process and replays request generation and needle grading
there with saved data. It cross-checks recorded exits, timeouts, statement judgments
and in-memory task outcomes. The Quality CLI runs tasks serially. Adjacent UTC
boundaries may be equal. An overlap puts the comparison on hold for possible
clock changes or mixed receipts. Elapsed time still comes from the monotonic clock.
The pinned progress governor must produce the recorded notices at the right turns.
An answer after a mandatory stop invalidates the transcript.

Replay applies only recorded file writes and patches in memory. It checks each
editable file against the original task, final diff and SHA-256.
The [Quality checks](protocol5_quality.py) reject successful hidden tests on
the known failing original Python and Node implementations, even after edits to
public tests. Go also compiles public test code, so its original-file check
requires both files to be unchanged. The original PDF script raises an exception.
Even one successful execution or judge record for that script is inconsistent.
If the transaction count fails, the pinned statements cannot pass order, values,
text preservation or extractable-name checks. The visual check stays independent.
These checks preserve completed wrong answers and do not certify changed code.

Replay never runs
submitted code, Docker tests or Go formatting. If a tool such as the formatter
changed a file beyond what the recorded edits explain, keep the receipt for
review and withhold the comparison. The suite does not record every intermediate
file state. Keep the whole private
directory, including upstream `official/` and `SHA256SUMS`, metadata, `run.json`,
`client.log`, `client.json`, any validator log and status, `exit.json` and the outer
`inventory.json`. Success requires collection, validation and a saved inventory
covering the final exit record. A successful client exit can still fail validation. Keep the
printed inventory digest independently.
Checksums detect file changes relative to a trusted receipt. They cannot establish
that an arbitrary directory came from a live endpoint.

An exit failure means hold the comparison. Keep failed attempts. No retry, repair,
seed selection or substitution.

* Sparkplug can truncate echoes under cache pressure. Require every prompt position,
  its offset and score (except the unscored initial token), plus the generated token.
  Reject missing or non-finite scores, including the server sentinel. The official
  request never switches to the zero-output fast path or adds a Sparkplug extension.
* Sparkplug may ignore `cache_salt` or reject it under strict parsing. Replay the
  official ID generator offline against recorded tokenizer responses. Require an
  integer cache count below the input length in every lane, including explicit
  zero on each cold prefill. A replay may
  legitimately miss. The test makes no assertion of salt isolation.
* A wrong completed structured answer, failed task grade or wrong lookup remains
  negative evidence. Upstream gates and scores stay unchanged. Identical answers
  after whitespace normalization trigger `duplicate_output_review` with the two
  case labels, prompt hashes and common answer hash. Compare both raw prompts,
  their responses and cache counters before submission. A repeated answer alone
  does not show a repeated prompt. Unexpected prompt reuse, missing streams
  and mixed receipts fail validation.

Review the reported lane values and the original card against the
[submission rules](https://github.com/Enntity/sparkmodelbench/blob/37fb27adbbcf37410f4f4c4a93aefc220f0ef0f3/SUBMISSIONS.md).
Even a complete receipt returns `rankable=false`. Official admission, a reproducible
published build, independent review and any ranking are external decisions.

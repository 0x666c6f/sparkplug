# Local agent harness

Run **Contract → Reconcile → Bounded Loop → Independent Verify → Evidence** in
an isolated Sparkplug checkout on a reviewed branch. This is a local supervisor
for one task. The dispatcher and experiment registry under `tools/sprint/`
continue to cover scheduling and experiment receipts. The harness shares the
registry's strict duplicate-field decoder, canonical JSON and SHA-256 helpers.
A registry, dispatch receipt or previous harness receipt grants no launch authority.

## Contract and checkpoints

Copy [contract.template.yaml](contract.template.yaml) to
`.agent-contract.local.yaml` at the repository root. The format is strict
UTF-8 JSON, a YAML 1.2 subset. `contract.py` is the executable schema.
Replace every placeholder in the CUDA sample with independently verified data.
For a CPU-only task use `"cuda": null`. A 1.0 decode ratio and 1.0 VRAM ratio
require no regression. Build time is a hard ceiling in seconds, and at least
the declared number of tests must pass. Goal and explicit path prefixes are
required. Unknown and duplicate fields, nonfinite values, invalid paths and
attempt limits outside 1–3 are refused. Omitted attempt counts are three.

Run from the candidate repository root. Set `reviewed_verifier` to a full
commit independently approved for verification and `reviewed_base` to the clean
task base on the candidate branch. The verifier pin must be an ancestor of the
base and candidate with identical protected verification and build inputs.
Only use a launcher read from that reviewed commit. It extracts the fixed
dependency set from Git into private scratch under `.agent-state/` and loads
no candidate Python before reconciliation.

```sh
set -e
agent_harness() {
    launcher=$(/usr/bin/git --no-replace-objects show "$reviewed_verifier:harness/verify.sh") || return
    printf '%s\n' "$launcher" | /bin/sh -s -- "$reviewed_verifier" "$@"
}
agent_harness init .agent-contract.local.yaml --base-sha "$reviewed_base"
agent_harness status .agent-contract.local.yaml
agent_harness verify .agent-contract.local.yaml
```

The exact contract bytes and verifier commit are frozen at initialization.
Commit reviewed changes locally under your normal Git authorization. To
checkpoint a new clean descendant on the same branch, supply both full
revisions explicitly.

```sh
agent_harness advance .agent-contract.local.yaml --from-sha "$old" --to-sha "$new"
```

Verification files, Cargo manifests and build scripts, test directories,
CI tooling, and benchmark reporting code are outside the writable scope even if
the contract includes a parent directory. The fixed CPU acceptance test is
`sparkplug-core --test image_sizes`. Task-specific or hosted tests can add
independent coverage through normal review. They do not replace this check.

## Bounded loop

The supervisor does not edit or commit candidate code. It reads a clean,
tracked Git checkout, checks actual branch and HEAD against the checkpoint,
and checks whether all mandatory stages can still run before admitting any
work. It reserves each hygiene, build, test, exactness or performance attempt
in durable state before starting it. Hygiene includes secrets, repository
hygiene, formatting, and build preflight. Both passing and failing invocations consume that
class's budget. A timeout ends the subprocess group. A lost verifier with a
pending action stops recovery until an independent reviewer reconciles it.
The harness never silently adopts a head or retries an ambiguous action.

One explicit `hypothesis` command is available per task. Further hypothesis
changes require external review of new measured evidence and a separately
approved contract. Neither advancing a commit nor changing hypotheses resets
the budget. On exhaustion, retain the evidence and stop. The escalation gives
the error class and command status, attempt counts, exact diff endpoints,
diff summary and blocker.

## Independent verification

Use the independently pinned verifier above, with a trusted offline
toolchain on PATH and pre-provisioned Cargo dependencies in the task's private
Cargo home or in reviewed offline vendor configuration. The harness does not
fetch dependencies or use a benchmark cache. Provisioning is separate from
verification. Verification starts with clean Git, immutable scope and
credential-pattern checks, then repository hygiene and exact formatting.
It builds with `nice -n 15`, `CARGO_BUILD_JOBS=1`, locked offline dependencies
and a fresh per-run target. The build and test commands require available
RAM of at least 60 GiB and free disk of at least 142,000,000,000 bytes. Unit
acceptance reads the fresh libtest summary and refuses zero/short execution,
skips or contradictory summaries.

A real CUDA contract additionally requires `agent_harness verify CONTRACT
--allow-cuda`. Provide a repository-local read-only MXFP4 artifact and its
verified full SHA-256 and payload BLAKE3, plus the single NVIDIA GB10 device
UUID. Freeze the raw native G-X1 and decode JSON reports and memory observations
from the exact task base after the instrumentation has been independently
reviewed. Use the same artifact path, device, profiles and settings. The
verifier checks native runtime identities and recomputes both sides of the
comparison. It requires a complete built-in G-X1 report with the fixed
ordered prompt fingerprints, token counts, artifact provenance and matching
engine and host settings. It also checks exact input and output IDs from all six passes of the actual default-head c1 K=2 decode
path. `--record-decode-evidence` collects those IDs from the measured requests
and serializes them after timing. Use the original single-suite reports. With
explicit `--k 2`, the suite is `decode`, the K axis is `[2]`, and the G-D1
gate and metrics use the section name `decode-k2`. This built-in MXFP4 run
reports `not_judged` for G-D1. The harness applies the frozen throughput
ratio separately and checks the cold and warm summaries against the passes.

Decode rate is recomputed as tokens after the first divided by time after the
first, averaged over the five warm passes. The memory metric is the maximum
positive integer-MiB `nvidia-smi` memory observation wholly within the warm
decode windows. Each warm window requires observations from the pinned device
with at most two seconds between consecutive observations or the window ends.
Freeze those observations with `start_ns`, `end_ns`, `bytes` and
`device_uuid` on the same Unix clock as the native report. Serial pass totals
and windows must fit a single run start in the stamped second. Each pass
constrains that start using its first token time minus TTFT and its end time
minus run duration, allowing 50 ms for boundary reads. Clock disagreement,
startup-only samples, unsupported telemetry, mixed modes, and multiple device
rows hold the gate. This is a sampled maximum and does not establish a
continuous or process-private memory bound on GB10.

Real verification opens the existing `/tmp/sp-gpu.lock` without creating or
truncating it, takes it exclusively and passes the held file descriptor to GPU
subprocesses. Resource checks run before GPU work. GPU jobs are local, bounded
in time, and produce fresh reports in the ignored state directory. Reconcile
Git and the contract immediately before and after each gate. A successful
real exit requires full acceptance on the exact clean checked revision.

## Evidence and offline fixtures

Each admitted run has its own private directory under
`.agent-state/<task_id>/`. The intent and each command reservation and result
are immutable records. The verifier syncs the completed `evidence.json` before
atomically publishing the run and its evidence digest in `state.json`.
Status checks that pointer against the exact Git revision, branch, contract,
verifier pin and mode. A refusal leaves earlier records intact. An active run
left after interruption requires independent reconciliation, even if a final
evidence file exists without a published pointer. An explicit checkpoint
clears the pointer for the previous revision and retains its run directory.

Evidence includes the full tested SHA, frozen contract hash, reviewed verifier
SHA, command arguments, process exit and timeout, observations, criteria, and
a PASS or FAIL. The state path refuses symlinks. The verifier assumes a
trusted local operator, reviewed baseline and candidate, and trusted offline
toolchain. The advisory locks and Git checks cannot sandbox candidate binaries,
make a supplied observation independently authentic, or prevent deliberate
changes by writers outside the task lock.

Run the lightweight offline suite with `python3 -IB harness/test_harness.py -v`.
The tests create disposable fixture Git checkouts inside the repository.
Fixture-only operations require a `fixture-` task slug and explicit
`--fixture`. They use fixed Python subprocesses and a private dummy GPU lock.
Success prints and records `FIXTURE_PASS` with mode `fixture`. A production
consumer must require mode `real`, result `PASS`, and the expected tested SHA
and contract hash. Fixture state cannot be opened in real mode.

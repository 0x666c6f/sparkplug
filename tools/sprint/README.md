# Offline dispatch prototypes

These are standalone CPU dry-run prototypes for synthetic inputs and private disposable logs.
The planner prints proposals; the libraries record local state. No decision, running label, claim,
intent or replay authorizes a workload. Only use fake callbacks. There is no live queue,
device ownership, launch or recovery service. No application or production integration invokes these tools.

## Snapshot planner (v1)

`gpu_dispatch.py` emits one dry-run decision for a single GPU queue snapshot. It reads JSON from stdin
and writes the decision to stdout. The caller supplies available memory and disk as whole GiB. The
CLI has no execution mode and does not open a lock or inspect host resources.

```bash
python3 tools/sprint/gpu_dispatch.py --available-memory-gib 80 --available-disk-gib 160 \
  --now 2026-01-02T03:00:00Z < snapshot.json
```

Omit `--now` to use the UTC clock. Supply both `--soak-start` and `--soak-end` to declare one
reservation in the same timestamp format. For example, this is a complete synthetic snapshot.

```json
{
  "schema_version": 1,
  "jobs": [
    {
      "job_id": "screen-01",
      "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "artifact_digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "binary_digest": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "protocol": "trial-v1",
      "flags": {"--tokens": "32", "--fixed": null},
      "seeds": [1, 2],
      "required_memory_gib": 60,
      "required_disk_gib": 142,
      "class": "screen",
      "expected_minutes": 5,
      "created_at": "2026-01-02T02:55:00Z",
      "status": "queued"
    }
  ]
}
```

### Snapshot contract

- The UTF-8 snapshot has a 1 MiB limit. Every field shown above is required. Unknown fields and
  repeated JSON keys invalidate the snapshot. Job IDs and protocol IDs are lowercase ASCII tokens
  of 1–64 characters using letters, digits, underscores and hyphens, starting with a letter or digit.
- Commits are full lowercase 40-hex Git IDs. Artifact and binary digests use `sha256:` followed by
  64 lowercase hex characters. The prototype checks their spelling only; it does not resolve them against trusted content.
- `flags` maps lowercase long-option names to strings or `null` for switches. Values use a bounded
  ASCII token grammar. It excludes whitespace, path separators, shell metacharacters and option-like
  values. The grammar does not establish protocol-specific validity. A lexically valid token grants no permission to run anything.
- `seeds` is a nonempty array of unique unsigned 64-bit integers. Seeds and flags are canonicalized
  independently of their input order. A repeated `job_id` or repeated workload tuple invalidates the
  entire snapshot, including duplicates in terminal records. The workload tuple consists of the commit,
  both digests, protocol, flag map and complete seed set. A partial seed overlap is a distinct workload
  in v1. The v1 planner does not retain identities across snapshots or implement durable replication.
- Resource requirements and expected minutes are positive integers through 2,147,483,647. Duration
  covers the entire job, including all seeds. Timestamps use `YYYY-MM-DDTHH:MM:SSZ`.
- Job classes are `screen`, `confirm` and `soak`. Status is one of `queued`, `claimed`, `running`,
  `interrupted`, `succeeded`, `failed` and `cancelled`. The input describes one device. An unresolved
  attempt (`claimed`, `running` or `interrupted`) defers every queued job on that device.

### Scheduling and audit

- A job must be queued, have arrived, and fit both capacities. Outside a reservation the planner
  selects the shortest eligible screen, then the oldest eligible confirm. At two hours of wait,
  eligible screens and confirms move ahead of new work and share FIFO order. Job ID breaks ties
  after timestamp. The age threshold is a priority rule and cannot guarantee a start time.
- Soak proposals fit within the explicit half-open reservation, oldest eligible first, and must fit the
  remaining window by the estimate. A screen or confirm may end exactly at the start of the window.
  The window is kept clear for soak arrivals even when there is currently no eligible soak. The reservation is a
  planning input, not a device lease. Estimates affect proposals only.
- Each audit record gives the job ID, observation time, queue wait in seconds, status, reason and
  start/end fields. Dry-run start/end fields are null. A valid snapshot exits 0 even when every job
  is deferred. Invalid input exits 2 with a refused report and no partial decisions. The fake-clock
  simulation fills start/end after the fake worker returns or raises and exercises a caller-supplied lease. Injected
  callbacks can have effects; supply fake callbacks only. It models one decision and has no persistent claims or retry state.

## Experiment registry (schema 1)

[experiment_registry.py](experiment_registry.py) records declared experiment outcomes and local gate receipts. Keys are
fingerprints of declared inputs, not proof of their provenance. The registry is a local log of records and uses Python 3
on Linux and its standard library.

The commands do not update a registry log. They read declared files; `gate-key` invokes Git and optional caller-selected
version probes. Probes can have side effects and are not sandboxed. The trailing command is data, not executed:

```sh
python3 -IB tools/sprint/experiment_registry.py key SPEC.json                      # the key of an entry
python3 -IB tools/sprint/experiment_registry.py plan --store LOG SPEC.json ...     # dry run: what would become of each
python3 -IB tools/sprint/experiment_registry.py list --store LOG [--live] [--json]
python3 -IB tools/sprint/experiment_registry.py check --store LOG --evidence DIR   # the log, and the reports it names
python3 -IB tools/sprint/experiment_registry.py gate-key --profile dev --features cuda --tool rustc -- cargo test -p sparkplug-cuda
```

There is no default log, and one that is not there is an error: a mistyped name would look like a registry in which
nothing has run. The library calls create and update disposable logs; they are not admission or launch APIs.

### An entry

A `SPEC.json` is one object. A field that is missing or unknown is refused, and so is a value such as `unknown`.

| Field | |
|---|---|
| `commit`, `tree` | full names of the git objects |
| `model`, `recipe`, `artifact_digest` | the digest is `sha256:` or `blake3:` and 64 digits |
| `binary_digest` | `sha256:` and 64 digits, of the program itself |
| `binary` | `commit` it was built from, `dirty`, `profile`, `features`, `toolchain` |
| `protocol` | `name`, `version`, and `replicates`: how many independent runs it asks for |
| `flags`, `workload`, `seeds` | the settings by name, the load (`name` at least), whole numbers |
| `hardware`, `software` | `gpu`, `memory_gib`; `kernel`, `driver`, `cuda`. `absent` for what is not there |
| `environment` | the variables that matter, by name; `{}` says that there are none |
| `class` | `screen`, `confirm` or `soak` |
| `required_memory_gib`, `required_disk_gib`, `expected_minutes` | not in the key |
| `job_id`, `replicate` (1), `repeat`, `created_at`, `status` (`queued`) | optional, and not in the key |

The objects may have more fields, which are in the key too. The order of names, features and seeds does not matter, and
`1.0` is `1`, but booleans are distinct from numbers. Validation rejects recognizable private identifiers such as
absolute paths, email addresses and private network addresses, not every possible sensitive value. Keep logs private.

### What becomes of it

| Verdict | Would queue | When |
|---|---|---|
| `run` | yes | nothing is known of it |
| `replicate` | yes | another run of the protocol's `replicates` is there, this one is not |
| `retry` | yes | the last attempt gave no result: `partial`, `error`, `invalid`, `stale` or `cancelled` |
| `repeat` | yes | it has a result, and the entry says in `repeat` why it runs beyond the protocol |
| `duplicate` | no | this run is queued, running or has passed |
| `negative` | no | this run has a negative result, or one run was `futile`, unless explicitly repeated |
| `baseline` | no | its runs are an approved baseline in the local log |
| `stale` | no | the binary was built from another commit, or from files in no commit |

`protocol.replicates` is in the key, so nobody adds runs to an experiment after seeing its first ones. A `negative` run
does not end the others: the protocol judges them together. `related` names experiments without success that differ in
seeds, protocol or class alone. They stop nothing.

A job goes from `queued` to `running` and to a result (`passed`, `negative`, `futile`) or to none. A result can still
become `invalid`, with a reason. `passed` and `negative` need a report of every seed, `futile` of at least one. A report
is recorded by its relative name, digest, size and integer seed labels. The registry checks metadata and duplicate report ownership; checks that reread bytes are separate. `approve` reads the reports again, asks for every run of the protocol, and has an end.

### Library boundary

- `add` updates under an advisory local lock; an already queued ID can return `go` repeatedly. This is not a unique claim.
- `start` hashes a named file and records `running` or `stale`. The library does not launch a process or verify current ownership, resources, liveness or futility. A queued sibling may record running even after another result is futile.
- Status, phase, evidence and approval are local records, not proofs of events or authority to run. Explicit legacy repeat can override earlier outcomes.
- The legacy API may make an entry eligible again after a partial or error record. Preserve histories and hold ambiguous attempts; never interpret an uncertain record as safe to retry.
- A refusal or exception is not proof that no write occurred. Stop on damage or uncertain history and retain the evidence.

### Receipts of local gates

`gate(...)` gives the key of a gate: the commit; the contents, mode and tracking of every file that git does not ignore;
the command, profile and features; what each tool says of its version, or that it is absent; and all variables but those
of the login session. Of the variables it keeps one digest, since a value can be a secret.

A key fingerprints declared inputs; it is not a complete or trusted build attestation. Optional version
probes run caller-selected programs. Use synthetic input and fake probes in tests. No receipt skips hosted CI.

- If the files changed while it ran, there is no receipt. If the same key has also failed, no receipt counts.
- `CARGO_TARGET_DIR` has to be in the checkout, or the caller says that no other checkout builds there (`own_target`). Two
  checkouts that say so of one directory are refused.
- Where `CI` or `GITHUB_ACTIONS` is set there is neither a key nor an answer: hosted CI runs every gate.

### Storage

Schema 1 uses numbered checksummed JSON records and syncs changes on write. It can ignore an incomplete
tail on read and discard it on a later write; this is not physical durability or proof of a successful
action. Complete corruption stops readers and writers. The checksum is not a signature. A refusal
or storage error may leave ambiguous state. Preserve all copies and stop on uncertainty.

### What it does not do

- It does not look up `commit` and `tree` in git, or read the artifact: it takes the digests it is given.
- `seeds` that overlap, such as `[1]` and `[1, 2]`, are two experiments; `related` shows only those without success.
- It takes a dispatcher's word for a `status`, and does not read numbers out of a report.
- A gate key does not cover ignored files, `~/.cargo/config.toml`, files outside the checkout that a variable names, or
  what an earlier build left in the target directory.
- The lock is `flock`, for one machine and a local file system.
- Each call reads the whole log. No latency or throughput claim is made for this prototype.

## Isolated dispatch contract

`dispatch_contract.py` combines the registry's full experiment key and replicate
with per-row dry-run planner validation and a separate schema-2 append-only ledger. It does not use v1 snapshot
deduplication; its full registry key and replicate are the identity. It has no command-line launcher. Tests use an explicitly created temporary file and two
CPU clients that compete for a claim under the file's exclusive `flock`.

A proposal carries the ledger revision, run identity, clock and policy epoch.
Claim and intent each sample the injected clock, available bytes and complete
phase bounds while holding the ledger lock. Missing or invalid per-candidate phase bounds exclude that candidate; an
interrupted attempt holds selection globally. The samples are supplied by callers, not trusted host measurements.
Intent is a synced record for the original claimant and attempt, not permission to launch. Replay returns the existing
receipt without a fresh resource observation or another intent. A pre-intent recovery models a requeue based only on
visible history; post-intent recovery leaves an interrupted record. No real recovery action is provided for ambiguous
histories. Unlike schema 1, an incomplete or corrupt complete frame is rejected and never repaired here.

Create a new ledger with `DispatchContract.create`. Opening one requires a
`LedgerWitness` from `checkpoint()`. The caller must retain its latest
acknowledged witness outside the ledger's rollback domain and supply it on
reopen. Under the file lock, the adapter requires the same device and inode and
the exact witnessed prefix. Valid appends after that prefix are allowed.
A replacement with identical bytes or losing any witnessed complete frame
requires reconciliation. Reads do not advance the checkpoint. A synced write
or synced receipt replay does.

The path is checked again before append and before acknowledging synced writes.
Keep the directory private and all ledger writers on this lock. The pathname
checks do not make an out-of-band rename or write atomic with the append. If the
path changes after the pre-append check, the old inode may still contain an
unacknowledged frame. A stale witness cannot detect the loss of an unwitnessed complete suffix. Corruption or replacement is never repaired here. A lost or outdated witness
requires external evidence before resolving what happened.

This isolated format cannot migrate legacy registry data or prove storage
survives physical power loss. An independent owner must retain the witness and
reconcile any ambiguous intent against verified external evidence. There is no trusted external witness store, automatic reconciliation, verified host observer, outcome provenance, device lock, worker lifecycle, or at-most-once launch guarantee. No supplied label, receipt or injected sample can establish any of these.

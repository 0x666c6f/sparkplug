# Deploying `sparkplug serve` on a DGX Spark

This runbook covers running `sparkplug serve` as a systemd service on a DGX Spark (GB10), operating
it, and benchmarking it against the vLLM W25 v3 baseline with
[prod-bench](../tools/prod_bench/README.md). The unit and its files are in
[`deploy/systemd/`](../deploy/systemd/).

> **Status: written, not yet run on a GPU.**
>
> - The unit passes `systemd-analyze verify` (systemd 255).
> - `cargo test -p sparkplug-cli --test deploy` reads the unit and the environment example as systemd
>   does and runs the real binary with them, on the reference backend and a tiny model: the server
>   starts, `sparkplug-wait-ready` sees it, SIGTERM drains it, and the restart rules match the exit
>   codes. systemd itself has never run the unit.
> - `sparkplug serve` has run on the GPU by hand ([M2_NOTES.md](M2_NOTES.md) §10), never as this service.
> - The first deployment on a Spark is therefore also the first test of this document.
> - Every number below is tagged with its source. This document makes no performance claim of its
>   own.
> - `sparkplug doctor` (§5) has run on a DGX Spark, but only as a build without CUDA. Its test of the
>   CUDA driver has never been executed.

## 1. Prerequisites

- **Hardware.** A DGX Spark (GB10) with the NVIDIA driver, CUDA 13, and `nvcc` on the path or
  `CUDA_HOME` set (for the build). Spark A shows 121 GiB of unified memory to the OS `[MEASURED:
  free -h in <baseline-run>/evidence/serving.md]`.
- **Toolchain.** Rust 1.85 or newer (rustup).
- **Disk.** Room for the artifact: 31.756 GB of payload `[MEASURED: M0_NOTES.md, tiers]`, plus the
  checkpoint it is converted from.
- **Exclusive GPU.** Nothing else on the GPU while benchmarking. See §8.

## 2. Build and convert

On the Spark, from the repository root:

```sh
cargo build --release -p sparkplug-cli --features cuda
cargo test --release -p sparkplug-cuda --features cuda      # kernel parity on the device
cargo build --release -p prod-bench
target/release/sparkplug --version                          # must say cuda=on
```

Convert the weights once. This step needs no GPU:

```sh
target/release/sparkplug convert --from-safetensors <checkpoint-dir> --w25 <moe_wht64_ldlq_225.bin> \
    --shortlist <shortlist_union_fr_44800.json> -o nemochonk-nano.splug --verify
```

## 3. Install

The layout is the one the unit expects. Run as root:

```sh
useradd --system --home-dir /var/lib/sparkplug --no-create-home --shell /usr/sbin/nologin sparkplug
install -D -m 0755 target/release/sparkplug               /opt/sparkplug/bin/sparkplug
install -D -m 0755 deploy/systemd/sparkplug-wait-ready     /opt/sparkplug/bin/sparkplug-wait-ready
install -D -m 0644 docs/OPS_DEPLOY.md                      /opt/sparkplug/share/doc/OPS_DEPLOY.md
install -D -m 0644 deploy/systemd/sparkplug.service        /etc/systemd/system/sparkplug.service
install -D -m 0600 deploy/systemd/sparkplug.env.example    /etc/sparkplug/sparkplug.env
install -d -o sparkplug -g sparkplug -m 0750               /var/lib/sparkplug
install -o sparkplug -g sparkplug -m 0640 nemochonk-nano.splug /var/lib/sparkplug/nemochonk-nano.splug
```

**Then drop the new copy from the page cache, once.** A file that was written or read with
`write()`/`read()`, as `install` and `cp` do, sits in small page-cache folios. It loads several
times slower than one the loader read in through its `MADV_HUGEPAGE` mapping, which sits in 2 MiB
folios:

| tier | small folios | 2 MiB folios |
|---|---:|---:|
| `pageable` | 0.67–0.83 s | 0.11 s |
| `registered` | 1.71–1.89 s | 0.62 s |

`[MEASURED: M0_NOTES.md, tiers]`. The difference lasts until the file's cache is dropped:

```sh
sync /var/lib/sparkplug/nemochonk-nano.splug
dd if=/var/lib/sparkplug/nemochonk-nano.splug iflag=nocache count=0 status=none
```

The next start reads the file from disk, and every start after that finds it in 2 MiB folios. Each
start logs `artifact pages: X of Y GiB mapped with 2 MiB entries (FilePmdMapped)` and exports the
gauge `sparkplug_weights_pmd_mapped_bytes`. X close to Y is the good state. Without a start,
`sparkplug doctor` (§5) tells which state the file is in. Only the file's owner and root can see it.

## 4. Configure

The configuration lives in `/etc/sparkplug/sparkplug.env`, edited with `sudoedit`. The example file
documents every entry. In short:

- **Variables.** Every flag of `sparkplug serve` has a `SPARKPLUG_*` variable (`sparkplug serve
  --help`), and the artifact is `SPARKPLUG_MODEL`. Booleans take 1 or 0 (or true/false). One
  `KEY=VALUE` a line, with no comment after a value. To unset a variable, comment its line out. An
  empty value is an error. So is any other that would let the server start and then refuse every
  request: it exits with 2 and names the flag before it reads the artifact.
- **Defaults.** The unit sets `SPARKPLUG_HOST=127.0.0.1`, `SPARKPLUG_PORT=8000`, JSON logs,
  `SPARKPLUG_WARMUP=1` and a 30 s shutdown grace. The env file overrides any of them.
- **Address.** There is no TLS. Keep `127.0.0.1` unless a TLS proxy or a trusted network is in
  front.
- **API key.** `SPARKPLUG_API_KEY` protects everything but `/healthz`, `/health` and `/metrics`.
  The file is mode 0600 for that reason.
- **Served names.** `SPARKPLUG_SERVED_MODEL_NAME` carries one name. For several (say, to answer to
  `spark` as the baseline did), set
  `SPARKPLUG_EXTRA_ARGS="--served-model-name nemochonk-nano spark"`.
- **Other flags.** Anything else goes in `SPARKPLUG_EXTRA_ARGS`, which is split on white space.
- **A file of flags.** `SPARKPLUG_CONFIG=/etc/sparkplug/sparkplug.toml` adds a TOML file, which can
  hold lists and comments, and which `sparkplug run` and `bench` can share (`--config`). The
  [example](../deploy/systemd/sparkplug.toml.example) shows the syntax. A variable wins over the
  file, whether `sparkplug.env` or the unit sets it: take the variables out of `sparkplug.env` that
  the file is to set. `SPARKPLUG_HOST` and `SPARKPLUG_PORT` stay, because the readiness probe reads
  them. The first line of the log says what the file sets and what a variable overrides. The server
  reads the file itself, so the user `sparkplug` needs access to it:
  `install -m 0644 deploy/systemd/sparkplug.toml.example /etc/sparkplug/sparkplug.toml`.

Changes to the unit go in a drop-in (`systemctl edit sparkplug`), so that a reinstall of the unit
file keeps them.

## 5. Run

**Before the first start**, and whenever a start fails, ask `sparkplug doctor`. It takes the flags
and variables of `serve` and says what would stop the server on this machine or slow it down. It
loads no weights. Run it as the unit runs the server, with the same user, limits and variables:

```sh
systemd-run --quiet --pipe --wait --collect -p User=sparkplug -p LimitMEMLOCK=infinity \
  -p EnvironmentFile=/etc/sparkplug/sparkplug.env /opt/sparkplug/bin/sparkplug doctor '$SPARKPLUG_EXTRA_ARGS'
```

| check | what it looks at |
|---|---|
| `driver` | the NVIDIA driver, its device nodes, and that CUDA starts |
| `artifact` | the file opens, and its header and tables are intact; the weights are only checked with `--verify-payload` |
| `page_cache` | how much of the weights is cached, and how much of that in 2 MiB folios (§3) |
| `huge_pages` | the THP mode (§7) |
| `memlock` | the locked-memory limit against what `--mlock` has to lock (§7) |
| `memory` | the available memory against the weights, the slots, the prefix cache and the scratch space |
| `ssd_cache` | with `--ssd-cache` only: that directory can be used. A cache that another server has open is not noticed |
| `trace_out` | with `--trace-out` only: that file can be written |
| `port` | the address is free |

Every finding comes with one line of advice. The exit code is the one `serve` would end with (§6), or 0
if it would start. `--json` prints the same for a program. While the service runs, the doctor finds
its port taken and its memory in use.

`sparkplug doctor --bundle FILE.tar.gz [--json]` reads a diagnostic bundle instead, on any machine: the
state of the server it is from, what was wrong with it, and how long its last steps took. The exit
code is about the file: 0 if it can be read, whatever it says, 3 if it is damaged or no bundle, 6 if it
cannot be opened. `tar -xzf` opens a bundle too. No key, no text of a request, no home directory, no
name of the host and no IP address is in it. The addresses that every machine has stay, such as 127.0.0.1
and 0.0.0.0: they say whether others can reach the server. The name of another machine may be in it, such
as that of the collector in `--otlp-endpoint`.

Then start the service:

```sh
systemctl daemon-reload
systemctl enable --now sparkplug       # returns once /healthz answers 200, or fails
systemctl status sparkplug
journalctl -u sparkplug -f
```

Smoke checks. Add `-H "Authorization: Bearer $KEY"` to `/v1/*` if a key is set:

```sh
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/models                     # x_sparkplug: arch, recipe, artifact_uuid, mtp_k
curl -s http://127.0.0.1:8000/metrics | grep -E '^sparkplug_(build_info|engine_state)'
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"temperature":0}'
target/release/prod-bench needle --url http://127.0.0.1:8000 --gate   # three 32K prompts, gate G-A2
```

To watch it, [deploy/observability](../deploy/observability/README.md) has a Prometheus scrape job, alert
rules and a Grafana dashboard. `SPARKPLUG_OTLP_ENDPOINT` sends a trace of each request to an OpenTelemetry
collector.

## 6. Lifecycle

| event | what happens |
|---|---|
| start | The unit stays `activating` while `sparkplug-wait-ready` polls `/healthz`. It turns `active` at the first 200, or fails if the server exits or reports `failed`, or if 300 s (`TimeoutStartSec`) pass. A slow first start from a cold disk may need a drop-in with a larger `TimeoutStartSec` and the probe's argument raised with it. |
| stop | `systemctl stop` sends SIGTERM and the server drains: new requests get 503 `shutting_down` and `/healthz` says `draining`, the active requests get `SPARKPLUG_SHUTDOWN_GRACE` seconds (30) and are then cancelled, connections get 2 s to close, and serve exits 0. `TimeoutStopSec=45` leaves room for that before systemd's SIGKILL. Raise it with the grace. |
| restart, config change | `systemctl restart sparkplug` drains, then starts. There is no reload. |
| device fault | The server ends itself. The requests it had are answered with 500 `device_fault`, `/healthz` says `failed`, and the process exits 9: within 2 s or so, 10 s at most. systemd then restarts it as after a crash. A fault in the warm-up step ends the start the same way, before the port opens. |
| crash | `Restart=on-failure` after 5 s, at most 3 starts in 5 minutes, then the unit stays failed. Clear it with `systemctl reset-failed sparkplug` once the cause is fixed. |
| exit that a restart can't fix | No restart for exits 2, 3, 4, 5, 6, 7 (below). |

Exit codes ([API_AND_CLI.md](API_AND_CLI.md) §1.3):

| code | meaning | first thing to check |
|---:|---|---|
| 0 | stopped after a drain | |
| 1 | unclassified failure | `journalctl -u sparkplug` |
| 2 | usage: bad flag or value | the env file, `SPARKPLUG_EXTRA_ARGS`, the file in `SPARKPLUG_CONFIG` |
| 3 | invalid artifact: magic, version, checksum, truncation, architecture or recipe | `SPARKPLUG_MODEL`; reconvert with `--verify` |
| 4 | device unsupported or CUDA initialisation failed | `nvidia-smi`, `ls -l /dev/nvidia*`, `sparkplug --version` says `cuda=on`; see §10 for the sandbox |
| 5 | not enough memory for the configuration | another process on the unified memory, e.g. a vLLM still running (§8); `sparkplug doctor` (§5) names smaller values that fit |
| 6 | I/O: the port is taken, or the artifact or the file in `SPARKPLUG_CONFIG` is unreadable | `ss -ltnp 'sport = :8000'`; `sparkplug` may read both files |
| 7 | conversion source mismatch | (convert only) |
| 9 | device fault while serving | journal, `dmesg` (Xid errors); the unit restarts |
| 130 / 143 | a second SIGINT / SIGTERM during a drain | |

## 7. Memory

- **mlock.** `--mlock auto` (the default) locks the pages the device reads from the page cache,
  but only where nothing else pins them and only if `RLIMIT_MEMLOCK` allows it. The unit sets
  `LimitMEMLOCK=infinity`.
- **Page cache.** The cold-start gate (< 3 s, SPEC G-C3) is defined with the artifact in the page
  cache. Large file copies, other big models and `drop_caches` evict it. The next start then reads
  from disk.
- **Transparent huge pages.** The loader's mapping asks for huge pages (`MADV_HUGEPAGE`), which
  needs THP mode `madvise` or `always`. Check with `cat /sys/kernel/mm/transparent_hugepage/enabled`.
  Spark A runs `madvise` `[MEASURED: SPEC.md §3]`.
- **Residency.** `SPARKPLUG_RESIDENCY=auto` picks the tier. The tiers and their load times are in
  [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7 and [M0_NOTES.md](M0_NOTES.md).

## 8. One server on the GPU at a time

The W25 v3 baseline's vLLM EngineCore held 49,481 MiB of GPU memory `[MEASURED: nvidia-smi in
<baseline-run>/evidence/serving.md]`. Memory aside, two servers share the GPU's bandwidth and SMs, so
neither one's timing means anything while the other runs. The study's rule is to benchmark only on
a fresh server, never next to live traffic `[STUDY.md §5, common protocol]`.

- **Before measuring.** `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`
  must list the server under test and nothing else.
- **If the baseline runs as a unit**, make the two exclusive with a drop-in:
  `systemctl edit sparkplug`, then

  ```ini
  [Unit]
  Conflicts=<baseline>.service
  ```

  Starting either unit then stops the other.

## 9. Benchmarking against the baseline

The study sets three rules for this `[STUDY.md §5]`:

- **Control.** The control is W25 v3 relaunched **in the same session** with identical flags.
- **No historical control.** Historical numbers are not an acceptable control: the 92.94 / 180.69 /
  237.96 tok/s of the study were measured with a different protocol
  ([prod-bench README](../tools/prod_bench/README.md), *How the historical numbers differ*).
- **Not on the live deployment.** Use a maintenance window.

The procedure alternates one server at a time, both measured by the same prod-bench binary:

```sh
R=results/$(date +%Y%m%d-%H%M)
DS=/path/to/gsm8k/test.jsonl                   # rows with question and gold, as the study's harness used

# 1. The control: vLLM W25 v3 with its recorded launch command, alone on the GPU.
#    The study served it as `spark` on 127.0.0.1.
systemctl stop sparkplug
#    … start the baseline, wait for its /health …
prod-bench suite --url http://127.0.0.1:<baseline-port> --model spark --label vllm-w25v3 \
  --temperatures 0,0.6 --gsm8k-dataset "$DS" --out-dir "$R/vllm"
#    … stop the baseline; nvidia-smi lists no compute app …

# 2. The candidate: sparkplug, alone on the GPU.
systemctl start sparkplug
prod-bench suite --url http://127.0.0.1:8000 --label sparkplug \
  --temperatures 0,0.6 --gsm8k-dataset "$DS" --gsm8k-baseline "$R/vllm/gsm8k.jsonl" \
  --out-dir "$R/sparkplug" --gate

# 3. The comparison: per-setting win / parity / regression, paired GSM8K, Needle, the gates.
prod-bench compare --baseline "$R/vllm" --candidate "$R/sparkplug" \
  --out-md "$R/compare.md" --out-json "$R/compare.json"
```

**Pairing.** G-Q1 pairs against the baseline's per-item results. Pairing against the same-session
control (as above) is the study's G3 practice. The W25 v3 reference rows (289 / 300 correct
`[MEASURED: <baseline-run>/evidence/gsm.jsonl]`) work as well: `--gsm8k-baseline <copy of gsm.jsonl>`.
That file is not part of this repository, so archive a copy with the results.

**Drift.** For a stronger result, run the order both ways (A B B A) and compare each candidate run
with its neighbouring control.

Check that the two sides are comparable before reading the numbers:

1. **Prompt rendering.** Both servers must report 5,633 prompt tokens for the bench prompt. prod-bench
   checks this and marks a setting *not comparable* otherwise. A different count means a different
   chat template or reasoning setting: sparkplug renders `reasoning_effort` `high` unless the request
   sets it.
2. **Exact token counts.** Every stream must emit 256 tokens. `sparkplug serve` doesn't implement
   `ignore_eos`, so a stream that meets EOS early is flagged, and that setting isn't comparable.
3. **Sampling.** Only T = 0.6 is affected; T = 0 is greedy. sparkplug applies `top_p 1.0` and
   `min_p 0.005` unless a request sets them; vLLM applies the model's generation config. If they
   differ, pin both sides with `--extra-body '{"top_p": 1.0, "min_p": 0.005}'`. Both servers accept
   these fields.
4. **K.** The baseline ran MTP = 2 `[MEASURED: <baseline-run>/evidence/serving.md]`. The report shows
   sparkplug's `mtp_k`. G-D1 and G-D2 are judged at K = 2, or at the K the engine chooses where it
   does (`mtp_k` is `"auto"` then).

**Record keeping.** Keep the whole `$R` directory. The JSON files hold every stream's chunk
timings, the full configuration and both servers' self-descriptions. Quote a number from it with
its file. Anything derived from it is an estimate until measured.

## 10. Upgrade, rollback, troubleshooting

**Upgrade** (`install` replaces a running binary safely; `cp` does not):

```sh
install -m 0755 /opt/sparkplug/bin/sparkplug /opt/sparkplug/bin/sparkplug.prev
install -m 0755 target/release/sparkplug /opt/sparkplug/bin/sparkplug
systemctl restart sparkplug
```

**New artifact.** Install it under a new name, drop its page cache (§3), point `SPARKPLUG_MODEL` at
it and restart. `artifact_uuid` in `/v1/models` confirms which one is served. Keep the old artifact
until the new one has passed its gates.

**Rollback:**

```sh
install -m 0755 /opt/sparkplug/bin/sparkplug.prev /opt/sparkplug/bin/sparkplug
systemctl restart sparkplug
```

To go back to the vLLM baseline, `systemctl disable --now sparkplug`, then start the baseline its
usual way.

**Troubleshooting:**

| symptom | check |
|---|---|
| the unit fails at once | `systemctl status sparkplug` shows the exit code (table in §6); the journal has the message; `sparkplug doctor` (§5) finds the common causes |
| a setting of `sparkplug.toml` has no effect | a variable overrides it: the first line of the log names it (§4) |
| `activating` for minutes, then a timeout | a cold disk or a slow first start: raise `TimeoutStartSec` and the probe's argument in a drop-in; the journal shows which stage is slow |
| CUDA works from a shell, not under systemd | run it as the service user: `sudo -u sparkplug /opt/sparkplug/bin/sparkplug serve /var/lib/sparkplug/nemochonk-nano.splug --port 8001`. If that works, the sandbox is the cause: turn its options off one at a time in a drop-in (`NoNewPrivileges=no`, `ProtectKernelTunables=no`, …) |
| `/dev/nvidia-uvm` is missing | the unit's `ExecStartPre` runs `nvidia-modprobe -u -c=0`; check that `/usr/bin/nvidia-modprobe` exists |
| mlock warnings | `LimitMEMLOCK=infinity` must be in effect: `systemctl show sparkplug -p LimitMEMLOCK` |
| slow starts after copying the artifact | the copy left small folios: drop its page cache once (§3) |
| `/healthz` says `draining` | a stop or restart is in progress |
| prod-bench: *not comparable* | the report's protocol notes: an early EOS, or a prompt-token count that isn't 5,633 |

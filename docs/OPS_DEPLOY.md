# Deploying `sparkplug serve` on a DGX Spark

This runbook covers running `sparkplug serve` as a systemd service on a DGX Spark (GB10), operating
it, and benchmarking it against the vLLM baseline with
[prod-bench](../tools/prod_bench/README.md). The unit and its files are in
[`deploy/systemd/`](../deploy/systemd/).

> **Status: tried under systemd on the CPU, not yet run on a GPU.**
>
> - systemd 255 has run the unit's rules for starting, restarting and stopping, on a DGX Spark, as units of a user
>   and with a tiny model on the reference backend:
>   [`deploy/systemd/try-as-user-unit`](../deploy/systemd/try-as-user-unit) does it again, without root and
>   without installing anything. §6 has what it found. What only the system's manager does is untried: `User=`, what
>   the sandbox does to files, processes and capabilities, the directories. The unit file itself passes
>   `systemd-analyze verify`.
> - `cargo test -p sparkplug-cli --test deploy` reads the unit and the environment example as systemd
>   does and runs the real binary with them: the server starts, `sparkplug-wait-ready` sees it, SIGTERM drains it,
>   the restart rules match the exit codes, and every series that the dashboard and the alerts read is there.
> - `python3 -B -m unittest discover -s tests` holds the unit, the example, the scripts beside them, the alerts, the
>   dashboard and the soak (§11) to the source. It needs Python 3.9 and no build. `tools/ci/ci.sh` does not run it.
> - `sparkplug serve` has run on the GPU by hand ([M2_NOTES.md](M2_NOTES.md) §10), never as this service.
> - The first deployment on a Spark is therefore also the first test of this document.
> - Every number below is tagged with its source. This document makes no performance claim of its
>   own.
> - `sparkplug doctor` (§5) has run on a DGX Spark, but only as a build without CUDA. Its test of the
>   CUDA driver has never been executed.
> - No known answers for the self-check (§3) have been recorded with the real model yet: that needs the GPU.

## 1. Prerequisites

- **Hardware.** A DGX Spark (GB10) with the NVIDIA driver, CUDA 13, and `nvcc` on the path or
  `CUDA_HOME` set (for the build). Spark A shows 121 GiB of unified memory to the OS `[MEASURED:
  free -h in <baseline-run>/evidence/serving.md]`.
- **Toolchain.** Rust 1.85 or newer (rustup).
- **Disk.** Room for the artifact, 54 GB in the default recipe `mxfp4` and 32 GB in `w25-int4-mxfp8`
  ([WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §8.4), plus the checkpoint it is converted from, 63 GB.
  With `mxfp4`, allow about 118 GB [ESTIMATE] locally or 172 GB [ESTIMATE] if the installed copy in §3 shares the
  filesystem with the checkpoint and conversion. Allow extra space for the build and temporary files.
- **Exclusive GPU.** Nothing else on the GPU while benchmarking. See §8.

## 2. Build and convert

On the Spark, from the repository root:

```sh
cargo build --release -p sparkplug-cli --features cuda
cargo test --release -p sparkplug-cuda --features cuda      # kernel parity on the device
cargo build --release -p prod-bench
target/release/sparkplug --version                          # must say cuda=on
```

Download the public checkpoint into `./checkpoint` as in the [quickstart](../README.md#quickstart).
Convert it once with speculative decoding enabled. This step needs no GPU.

```sh
target/release/sparkplug convert --from-safetensors ./checkpoint --shortlist-first 44800 -o nemochonk-nano.splug
```

That is recipe `mxfp4`, with the checkpoint's own experts at 4 bits. With `--w25 <moe_wht64_ldlq_225.bin>` it is
`w25-int4-mxfp8`, with experts at 2.25 bits: 21 GiB less memory and more tokens a second, for many streams or where other
programs need the memory ([README](../README.md#which-recipe)). Either serves with the same flags.

It verifies the artifact before it gives it its name. The [README](../README.md#where-the-inputs-come-from) says where the
inputs come from.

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

**With another residency than `device`, drop the new copy from the page cache, once.** A file that was written or read
with `write()`/`read()`, as `install` and `cp` do, sits in small page-cache folios. In tier `device`, the default on the
GPU, that no longer matters: the copies of the 54 GB artifact took 0.6 s with 5.5 GiB of it in 2 MiB pages, and 0.6 to
0.8 s with 28 to 39 GiB `[MEASURED]`. The other tiers load such a file several times slower than one
the loader read in through its `MADV_HUGEPAGE` mapping, which sits in 2 MiB folios:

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

**Then record the known answers, once**, when the environment file is as you want it (§4) and the server has passed
its gates (§5, §9). They are what the server checks itself with (§6). The service must not run meanwhile:

```sh
systemd-run --quiet --pipe --wait --collect -p User=sparkplug -p LimitMEMLOCK=infinity \
  -p EnvironmentFile=/etc/sparkplug/sparkplug.env \
  /opt/sparkplug/bin/sparkplug serve '$SPARKPLUG_EXTRA_ARGS' --self-check-record
```

It verifies the checksums of all weights, asks the engine, asks it again for all answers at once and one by one, and
writes `/var/lib/sparkplug/nemochonk-nano.selfcheck.json`, which the server finds by itself. The file belongs to
one artifact and one setting of the `--router-*` flags. Record it again after a change of either, and after an upgrade
that is meant to change what the model says; the prompts in the file stay as they are, so you can add your own.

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
- **Restarts that cost nobody a conversation.** `SPARKPLUG_SSD_CACHE=/var/cache/sparkplug/prefix` keeps the
  prefix cache on the SSD as well ([ADR-008](ADRs/ADR-008-ssd-prefix-cache.md)). It takes up to
  `SPARKPLUG_SSD_CACHE_BUDGET` there and writes nothing while less than 16 GiB are free. While the server runs it saves
  no more than `SPARKPLUG_SSD_CACHE_WRITE_RATE` in a second, and only when the engine is idle.
- **Other flags.** Anything else goes in `SPARKPLUG_EXTRA_ARGS`, which is split on white space. Not `--host` and
  `--port`: the readiness probe asks at the address in the variables, and the start would fail.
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

**What the sandbox closes.** The server sees no home directory, and it writes to `/var/lib/sparkplug`,
`/var/cache/sparkplug`, `/var/log/sparkplug` and a `/tmp` of its own, and nowhere else. An artifact in a home directory
needs `ProtectHome=read-only` in a drop-in. An SSD prefix cache or a trace file elsewhere needs `ReadWritePaths=DIR`,
and the directory has to belong to the user `sparkplug`. Without that the start ends with exit code 6 (§6).

### Which CPUs it runs on

One thread of the server drives the GPU, and every step waits for it. A GB10 has two clusters of ten CPUs, each with
an L3 of its own: five fast ones (Cortex-X925: 5–9 and 15–19) and five slower ones (Cortex-A725: 0–4 and 10–14)
`[MEASURED: cpu_capacity and cache/index3/shared_cpu_list in /sys/devices/system/cpu/cpu*]`. Linux may run any thread
on any of them, and as shipped sparkplug leaves it at that. There are two ways to say otherwise, and neither changes
a token:

| setting | on a GB10 |
|---|---|
| `SPARKPLUG_CPU_AFFINITY=auto` (`--cpu-affinity auto`) | the engine thread runs on 15–19 and every other thread on 5–9: HTTP, the tokenizer, the SSD prefix cache, and at the start those that load the weights |
| `SPARKPLUG_CPU_AFFINITY=5-9,15-19` | all threads of the server run on these ten |
| `CPUAffinity=5-9 15-19` in the unit | all processes of the unit run on these ten |

- **`auto` finds the CPUs itself**, on any machine. The fast ones are those in the upper half between the slowest and
  the fastest CPU. The engine thread gets the best cluster of them, by the L3 they share, and the other threads get the
  others; if there is only one, all threads share it. Where the CPUs are all about as fast, or Linux does not say how
  fast they are, it changes nothing.
- **A list is for one machine.** `5-9` means other CPUs on another one, or none:
  `grep . /sys/devices/system/cpu/cpu*/cpu_capacity` shows which are the fast ones. sparkplug wants commas between the
  ranges, where systemd also takes spaces, and exits 2 on a list that is none. What the machine does not have is left
  out. If nothing is left, sparkplug runs without the list, and a unit with such a `CPUAffinity=` does not start
  (`215/CPUAFFINITY`).
- **Both together.** `auto` divides what the server was given. With `CPUAffinity=5-9 15-19` in the unit that makes 15–19
  and 5–9 again; with `CPUAffinity=15-19` all threads share those five. A list in `SPARKPLUG_CPU_AFFINITY` replaces the
  unit's.
- **To see it.** The log says `--cpu-affinity auto: the engine thread runs on CPUs 15-19, everything else on 5-9`, or why
  nothing came of it, and `taskset -acp $(pidof sparkplug)` lists every thread.
- **What it takes away.** The HTTP server starts a worker for each CPU it may use, so 5 instead of 20, and at the start
  the eight threads that load the weights share those five CPUs.

What a step gains and a start loses has not been measured on a GPU, and the gates of [SPEC.md](SPEC.md) §10 are judged
without it. So measure before you keep it: `sparkplug bench <ARTIFACT> --suite decode`, then the same with `--cpu-affinity
auto`, and `--suite cold-start` likewise. For the unit's own setting use a drop-in:

```ini
[Service]
CPUAffinity=5-9 15-19
```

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
| `artifact` | the header and tables, plus the encoder and picture token IDs with `--vision`. Only explicit payload verification or recording known answers reads the weights |
| `page_cache` | how much of the weights is cached, and how much of that in 2 MiB folios (§3) |
| `huge_pages` | the THP mode (§7) |
| `memlock` | the locked-memory limit against what `--mlock` has to lock (§7) |
| `memory` | the available memory against the weights, the slots, the prefix cache and the scratch space, and what has to stay free (§7) |
| `ssd_cache` | with `--ssd-cache` only: that directory can be used, and 16 GiB are free on its drive. A cache that another server has open is not noticed |
| `trace_out` | with `--trace-out` only: that file can be written |
| `port` | the address is free |
| `self_check` | there are known answers, and they are this artifact's (§6) |

For images, use an artifact converted with `--vision` or add the encoder with `convert --base FILE --vision-from DIR -o NEW`.
If a cache cannot hold a restore point, use the byte minimum reported for that artifact, disable the RAM tier
with `--ram-tier 0` or omit `--ssd-cache` to disable the SSD tier. The server refuses undersized budgets before weight placement.

Every finding comes with one line of advice. The exit code is the one `serve` would end with (§6), or 0
if it would start. `--json` prints the same for a program. While the service runs, the doctor finds
its port taken and its memory in use. Run like this it is outside the unit's sandbox, so it does not notice a path that
only the sandbox closes (§4).

`sparkplug doctor --bundle FILE.tar.gz [--json]` reads a diagnostic bundle instead, on any machine: the
state of the server it is from, what was wrong with it, and how long its last steps took. The exit
code is about the file: 0 if it can be read, whatever it says, 3 if it is damaged or no bundle, 6 if it
cannot be opened. `tar -xzf` opens a bundle too. No key, no text of a request, no home directory, no
name of the host and no IP address is in it. The addresses that every machine has stay, such as 127.0.0.1
and 0.0.0.0: they say whether others can reach the server. The name of another machine may be in it, such
as that of the collector in `--otlp-endpoint`. A server with `--dashboard` writes one when it is asked:

```sh
curl -sOJ http://127.0.0.1:8000/debug/bundle                # with a key: -H "Authorization: Bearer $KEY"
```

Take it while the problem is there. A server whose engine has failed ends, and leaves no bundle behind.

Then start the service:

```sh
systemctl daemon-reload
systemctl enable --now sparkplug       # returns once /healthz answers 200 with "status": "ready", or fails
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

**After the first installation**, before anybody depends on the service, try what it does when something goes wrong.
A user's manager has done all of this (§6). The system's has not, and only that one knows `User=`, the directories and
what the sandbox does to files, processes and capabilities. As root, with the known answers of §3 in place:

```sh
systemd-analyze verify /etc/systemd/system/sparkplug.service          # says nothing about this unit
systemctl show sparkplug -p User -p LimitMEMLOCK -p TimeoutStopUSec -p Restart -p NRestarts
                                                                      # sparkplug, infinity, 1min 15s, on-failure, 0
curl -s -X POST http://127.0.0.1:8000/selfcheck                       # "status":"passed"

# A crash: systemd starts it again.
systemctl kill -s KILL sparkplug
until curl -sf -o /dev/null http://127.0.0.1:8000/healthz; do sleep 1; done
systemctl show sparkplug -p NRestarts                                 # 1

# A wrong answer: three servers end with 9, then the unit stays down.
cd /var/lib/sparkplug && cp -p nemochonk-nano.selfcheck.json right.json
python3 -c 'import json, sys; f = open(sys.argv[1], "r+"); known = json.load(f); known["prompts"][0]["tokens"][0] ^= 1
f.seek(0); json.dump(known, f); f.truncate()' nemochonk-nano.selfcheck.json
systemctl reset-failed sparkplug                                      # systemd counts the starts so far as well
systemctl restart sparkplug                                           # fails
until systemctl is-failed -q sparkplug; do sleep 1; done
systemctl show sparkplug -p NRestarts -p ExecMainStatus               # 3, 9
journalctl -u sparkplug -o cat | grep 'is wrong'                      # names the prompt and the token
mv right.json nemochonk-nano.selfcheck.json
systemctl reset-failed sparkplug
systemctl start sparkplug

# A stop: it drains, saves the conversations and ends with 0.
systemctl stop sparkplug
systemctl show sparkplug -p Result -p ExecMainStatus                  # success, 0
systemctl start sparkplug
```

To watch it, [deploy/observability](../deploy/observability/README.md) has a Prometheus scrape job, alert
rules and a Grafana dashboard. `SPARKPLUG_OTLP_ENDPOINT` sends a trace of each request to an OpenTelemetry
collector.

### The live page

`SPARKPLUG_DASHBOARD=1` adds a page that needs neither of them: http://127.0.0.1:8000/dashboard, with the speed, the pauses
and their causes, the requests, the memory and the warnings of the last hours
([API_AND_CLI.md](API_AND_CLI.md) §6.15). It answers only to the machine that the server runs on, whatever `--host` says. From
another one, take the port along:

```sh
ssh -L 8000:127.0.0.1:8000 spark      # then http://127.0.0.1:8000/dashboard on your own machine
```

`SPARKPLUG_DASHBOARD_ALLOW_OTHER_MACHINES=1` lets other machines ask as well, and whoever comes through a proxy on
this one. The page then goes over the network without encryption, so set `SPARKPLUG_API_KEY`, or let the proxy see to both. A
proxy on this machine that adds no `Forwarded`, `Via`, `X-Forwarded-For`, `X-Forwarded-Host` or `X-Real-IP` cannot be told from
somebody who sits at it: do not let one pass on `/dashboard`, `/v1/telemetry` and `/debug` by accident.

The page is off by default because nobody has measured yet what it costs beside steps on the GPU. Its thread does not
touch the engine's, and it is the first to wait when the CPUs are busy.

### One address for independent replicas

For fixed clients, assigning each one a server also keeps its conversation local. For clients that share one
address, [deploy/replicas.mjs](../deploy/replicas.mjs) is an optional loopback proxy. It runs separately with
Node.js (tested with Node 26). It neither starts engines nor moves state between them. Keep one engine on
each Spark. Route generation traffic through one proxy, keep the backends on a trusted network and put TLS
and access control in front of the proxy if needed. All replicas must enforce the same authentication.

Give it a trusted copy of one server's `GET /v1/models` response and the deployment manifest of **each**
replica. Verify the binary build, tokenizer, chat template, features including serving flags and image support
on each machine before filling in these labels. The proxy checks that the labels agree. The server cannot
attest them over HTTP. Update the file and restart the proxy when changing deployments.

```bash
# With SPARKPLUG_API_KEY set as on the servers. Omit the curl header for a server without a key.
curl -fsS -H "Authorization: Bearer $SPARKPLUG_API_KEY" http://first:8000/v1/models > models.json
jq '{
  port: 8080, models: .,
  replicas: [
    {url:"http://first:8000",  build:"release", tokenizer:"nano", template:"stock", features:"stock", images:false},
    {url:"http://second:8000", build:"release", tokenizer:"nano", template:"stock", features:"stock", images:false}
  ]
}' models.json > replicas.json
node deploy/replicas.mjs replicas.json
```

- Point clients at `http://localhost:8080`. The proxy forwards the four generation endpoints, Messages token
  counting and model lookups. Probe health and metrics on the individual servers. The proxy uses its own key
  only for model probes and forwards the caller's authentication unchanged.
- For each generation it prefers `X-Sparkplug-Session`, then `thread-id` on Responses or
  `x-claude-code-session-id` on Messages, then a string `prompt_cache_key`. Messages can also supply
  `session_id` inside the JSON string `metadata.user_id`. Choose a stable **conversation** key. The proxy
  separates model names, credentials and Claude children (`x-claude-code-agent-id`). It remembers at most
  16,384 digests for an hour since last use. Without a key, or after expiry, the least busy eligible server
  takes the call. Ties rotate. Always send the full history. A key gives no guarantee of a cache hit.
- Before dispatch the proxy checks the model list (except creation times) and health over the same connection
  it will use for the call. It skips failed, draining, incompatible, queued and fully occupied replicas and
  counts its own outstanding requests. A failed check or detected restart invalidates old assignments. Each
  round of probes has a one-second deadline. Moving to a different server can require a cold prefill.
  A refusal or broken stream leaves the previous assignment in place if that server is still healthy.
- JSON requests are buffered for routing. The default limit matches the server's 32 MiB. Set `maxBodyBytes`
  in the configuration to match a different server limit. An oversized request gets 413. With twice the
  limit already committed to requests or no eligible server, the proxy refuses before dispatch with 503 and
  `Retry-After`. Replies stream as they arrive. Closing the client connection cancels the upstream call.
- **No replay after dispatch.** Capacity can change after a check. A server refusal, including its
  `Retry-After`, goes back to the client. A failure after submission can mean an ambiguous 502 or an
  interrupted stream. Check the outcome before repeating a call that can trigger a tool.

The fault tests and the reference test run on loopback.

```bash
node --test --test-timeout=10000 deploy/replicas.test.mjs
cargo build --locked -p sparkplug-cli -p sparkplug-format --bin sparkplug --example loadprobe
node deploy/replicas.reference.mjs "${CARGO_TARGET_DIR:-target}/debug"
```

## 6. Lifecycle

| event | what happens |
|---|---|
| start | The server checks itself (below) before it listens. The unit stays `activating` while `sparkplug-wait-ready` polls `/healthz`. It turns `active` at the first 200 whose body says `"status": "ready"` (the status alone could be another program's on that port), or fails if the server exits or reports `failed`, or if the probe has waited 290 s; `TimeoutStartSec` (300 s) stands behind that. A slow first start from a cold disk may need a drop-in with a larger `TimeoutStartSec` and the probe's argument raised with it. |
| stop | `systemctl stop` sends SIGTERM and the server drains. New requests and those in the queue get 503 `shutting_down`, `/healthz` says `draining`, and the active requests get `SPARKPLUG_SHUTDOWN_GRACE` seconds (30); what is not done by then ends with the same error. After that the SSD prefix cache saves what is in the slots. It has 20 s for that, because a drive that others keep busy can need them ([ADR-008](ADRs/ADR-008-ssd-prefix-cache.md) has the figures); the log says if it was not enough. Then the self-check looks at the engine once more (5 s at most), connections get 2 s to close, and serve exits 0. An engine that hangs is given up some 10 s after the grace, or, if it begins to hang while it saves, when those 25 s are over; the process then ends with 9 within 10 s more. `TimeoutStopSec=75` leaves room for all of that before systemd's SIGKILL. Raise it with the grace: the grace and 40 s at least. |
| restart, config change | `systemctl restart sparkplug` drains, then starts. With `SPARKPLUG_SSD_CACHE` the conversations that were in the slots go on from the SSD, also those whose answer was cut off. There is no reload. |
| device fault | The server ends itself. The requests it had are answered with 500 `device_fault`, `/healthz` says `failed`, and the process exits 9: within 2 s or so, 10 s at most. systemd then restarts it as after a crash. A fault in the warm-up step ends the start the same way, before the port opens. |
| a request without numbers | Its logits were infinite or not a number. It ends with 500 `numeric_fault`, the others go on, and the log has an `ERROR` that says so. The self-check (below) then looks at the engine at once, and if an answer is wrong the server ends as above. It also ends if this happens to a fourth request within 5 minutes; requests that ran at the same time count as one. `sparkplug_numeric_faults_total` counts them. If the server still gives the right answers, look for what these requests have in common. |
| an engine that hangs | It has requests and gets nowhere for `SPARKPLUG_STALL_TIMEOUT` seconds (120 on a GPU): the same as a device fault. |
| a wrong answer | The self-check fails: the same again. The last line of the log names the prompt and the token. What the SSD prefix cache has saved since the last check that passed is deleted first. |
| crash | `Restart=on-failure` after 5 s, at most 3 starts in 5 minutes, then the unit stays failed. Clear it with `systemctl reset-failed sparkplug` once the cause is fixed. What was not on the SSD yet is computed again (below). |
| a full drive | Everybody is answered. The SSD prefix cache leaves 16 GiB of the drive to others: while less is free it gives up what it has and saves nothing. It tries again every 30 s, so there is nothing to do but make room. A restart meanwhile works too. Only if the drive does not have the few blocks that a start needs does the server go on without the cache: the log has an `ERROR` with `no room`, and it takes a restart with room to have it back. The alert for all of this is `SparkplugSsdCacheNotSaving`. |
| exit that a restart can't fix | No restart for exits 2, 3, 4, 5, 6, 7 (below). |

**Repeated readiness timeouts.** The default start limit catches fast failures. A probe that waits its full
deadline on each attempt can outlast the counting window and keep the service retrying. To bound that case,
install the optional drop-in and reload the unit definitions.

```sh
install -D -m 0644 deploy/systemd/slow-start-limit.conf /etc/systemd/system/sparkplug.service.d/slow-start-limit.conf
systemctl daemon-reload
```

The drop-in counts starts over 25 minutes. Manual starts count too, so a fourth intentional start can need
the recovery procedure in §10. With the shipped timeouts, three attempts including their pauses allow
`3 × (300 + 75 + 5) = 1140` seconds. If you extend the probe deadline, raise the start timeout with it.
Keep the interval longer than `StartLimitBurst × (TimeoutStartSec + TimeoutStopSec + RestartSec)` with
room for pre-start hooks and scheduling delays. A longer stall can still outlast the window.
The engine keeps its own numeric fault window. To try the drop-in at reduced scale, add
`--slow-start-limit` to `try-as-user-unit`.

**What a crash costs.** The engine saves conversations while it has nothing else to do, 20 ms after the last request
at the earliest. A server that always has a request saves nothing until it is told to stop: then it saves what is in
the slots, and what the slots have lost to other conversations by then is gone. `/metrics` says how many slots wait
(`sparkplug_ssd_prefix_cache_unsaved_slots`). A slot counts once its request has ended, which can be a moment after the
answer: everything is on the drive when `sparkplug_active_requests` is 0 as well. No answer depends on it. A conversation
that is not there is read from its beginning, which takes as long as the first time.

**What `try-as-user-unit` found**, with systemd 255 on a DGX Spark that was busy with other work, a tiny model on the
reference backend and a debug build `[MEASURED-CPU]`. The times are those of the unit's rules; a real model adds its own.

| case | result |
|---|---|
| a start | active and ready after 2.1 s; stopped while idle, it ends in 0.3 s with 0 |
| a wrong answer | the request for a check gets `self_check_failed`, the process ends with 9, one restart; serving again 7.4 s after the wrong answer, of which `RestartSec` is 5 s |
| a fault that stays | three servers end with 9, then the unit stays failed, 19.5 s after the first wrong answer; the journal names the prompt |
| a mistake in the configuration | exit code 2 and no restart |
| a kill (SIGKILL) | back by itself, with the same answer and 444 of 445 prompt tokens from the SSD |
| a stop under load | 8 answers under way, a grace of 5 s: all 8 are cut off and told so, exit code 0 after 5.5 s |
| a restart | 8 conversations, half of them in the middle of an answer, a grace of 2 s: ready again after 5.3 to 17.6 s in four runs, the longer ones while builds kept the drive busy: the conversations are saved first; all 8 go on from the SSD (3,280 of 3,288 prompt tokens) |

### Is it still right?

Checksums protect the weights on their way to the device. They do not show a kernel that computes something else on
this machine, or a server that started while the memory was full and gives coherent nonsense since then: that
happened once in development ([M2_NOTES.md](M2_NOTES.md) §11, item 5). The tokens show it. With the known answers of §3
the server asks its engine for them

- before it listens, all at once,
- every `SPARKPLUG_SELF_CHECK_INTERVAL` seconds (an hour), one after the other and beside the other requests,
- as soon as a request has ended with `numeric_fault`, all at once,
- whenever somebody asks: `curl -X POST http://127.0.0.1:8000/selfcheck` (with the API key, if there is one) answers
  200 `passed`, or 500 `self_check_failed` with the reason,
- and before the end of a server that has saved anything to the SSD since the last check. If the answer is wrong,
  that is deleted again.

One wrong token ends the server with exit code 9. The answers are greedy and were cut before the first token that was
not clearly the likeliest, so load and batching do not change them. `/metrics` counts the checks and says when one
last passed; two alerts watch that (§5). Without the file nothing of this happens, and the log and the doctor say so.

**What it does not see:** a fault that spares these prompts, and what was served between the fault and the next
check. A server that is killed while it is wrong leaves what it saved since the last check on the SSD: delete the
directory of `SPARKPLUG_SSD_CACHE` if you have reason to doubt it.

### Exit codes

From [API_AND_CLI.md](API_AND_CLI.md) §1.3:

| code | meaning | first thing to check |
|---:|---|---|
| 0 | stopped after a drain | |
| 1 | unclassified failure | `journalctl -u sparkplug` |
| 2 | usage: bad flag or value | the env file, `SPARKPLUG_EXTRA_ARGS`, the file in `SPARKPLUG_CONFIG` |
| 3 | invalid artifact: magic, version, checksum, truncation, architecture or recipe | `SPARKPLUG_MODEL`; reconvert with `--verify` |
| 4 | device unsupported or CUDA initialisation failed | `nvidia-smi`, `ls -l /dev/nvidia*`, `sparkplug --version` says `cuda=on`; see §10 for the sandbox |
| 5 | not enough memory for the configuration and what has to stay free (§7) | another process on the unified memory, e.g. a vLLM still running (§8); `sparkplug doctor` (§5) names smaller values that fit |
| 6 | I/O: the port is taken; the artifact, the known answers or the file in `SPARKPLUG_CONFIG` is unreadable; or the directory of `SPARKPLUG_SSD_CACHE` or the file of `SPARKPLUG_TRACE_OUT` cannot be written | `ss -ltnp 'sport = :8000'`; `sparkplug` may read the files and write to the directory, and the sandbox leaves them open (§4) |
| 7 | conversion source mismatch | (convert only) |
| 9 | device fault while serving, an engine that hangs, or a wrong answer in the self-check | the last line of the journal, `dmesg` (Xid errors); the unit restarts |
| 130 / 143 | a second SIGINT / SIGTERM during a drain | |

## 7. Memory

- **The plan.** On a GPU the server takes all its memory at the start: weights, slots, prefix cache, scratch space.
  `sparkplug_memory_plan_bytes` has the parts. After that nothing should grow, and a request cannot run the
  machine out of memory. A start that would leave less than `SPARKPLUG_MEMORY_RESERVE` (2 GiB) free ends with 5 before
  it has loaded anything, because a server that starts on a full machine may answer nonsense for its whole life (§6).
- **On the reference backend** the slots take their memory when they are first used. There the server works out what
  the KV rows, the state ring and the checkpoints of a request take, and answers 429 `memory_full` with `Retry-After` if
  the reserve would not be left. A start ends with 5 only if its plan is larger than the machine.
- **What to watch.** `sparkplug_process_memory_bytes{kind="committed"}` and `{kind="anonymous"}` are the server's own
  memory, and `sparkplug_unified_memory_bytes{kind="available"}` is the machine's, where a leak on the device would
  show. The alerts `SparkplugMemoryGrows` and `SparkplugLowMemory` watch them.
  On the GPU anonymous memory also grows by 5 to 9 MiB whenever a batch has a shape that did not run before, because
  the engine keeps the program of each shape: 318 MiB for 56 of them after seven minutes with eight clients, and
  about half a MiB a minute besides `[MEASURED: recipe mxfp4, --max-concurrency 8]`.
  `sparkplug_step_graphs` and `sparkplug_step_graph_host_bytes` say how many there are and what they take.
- **mlock.** `--mlock auto` (the default) locks the pages the device reads from the page cache,
  but only where nothing else pins them and only if `RLIMIT_MEMLOCK` allows it. The unit sets
  `LimitMEMLOCK=infinity`. With the weights in device memory, the default on the GPU, these are the pages that a start is
  about to copy, 2 GiB at a time, and only where memory is short, as with the 54 GB of recipe `mxfp4`. If they leave
  memory before they are copied, the start is slow, and beside a busy drive and another program on the GPU it can fail
  with `an illegal memory access` and Xid 109 in the kernel log (WEIGHT_FORMAT.md §7.6).
- **Page cache.** The cold-start gate (< 3 s, SPEC G-C3) is defined with an artifact of recipe
  `w25-int4-mxfp8` in the page cache. No start with the default recipe, whose file is 1.7
  times as large, has met it, and none will on this machine: about 4.1 s of such a start are not reading. Expect 6 to 7 s
  when the server ran before and 12 to 15 s with nothing of the file in memory (WEIGHT_FORMAT.md §7.6). Large file copies, other big
  models and `drop_caches` evict it. The next start then reads from disk.
- **Transparent huge pages.** The loader's mapping asks for huge pages (`MADV_HUGEPAGE`), which
  needs THP mode `madvise` or `always`. Check with `cat /sys/kernel/mm/transparent_hugepage/enabled`.
  Spark A runs `madvise` `[MEASURED: SPEC.md §3]`.
- **Residency.** `SPARKPLUG_RESIDENCY=auto` picks the tier. The tiers and their load times are in
  [WEIGHT_FORMAT.md](WEIGHT_FORMAT.md) §7 and [M0_NOTES.md](M0_NOTES.md).

## 8. One server on the GPU at a time

The baseline's vLLM EngineCore held 49,481 MiB of GPU memory `[MEASURED: nvidia-smi in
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

- **Control.** The control is the baseline, relaunched **in the same session** with identical flags.
- **No historical control.** Historical numbers are not an acceptable control: the 92.94 / 180.69 /
  237.96 tok/s of the study were measured with a different protocol
  ([prod-bench README](../tools/prod_bench/README.md), *How the historical numbers differ*).
- **Not on the live deployment.** Use a maintenance window.

The procedure alternates one server at a time, both measured by the same prod-bench binary:

```sh
R=results/$(date +%Y%m%d-%H%M)
DS=/path/to/gsm8k/test.jsonl                   # rows with question and gold, as the study's harness used

# 1. The control: the vLLM baseline with its recorded launch command, alone on the GPU.
#    The study served it as `spark` on 127.0.0.1.
systemctl stop sparkplug
#    … start the baseline, wait for its /health …
prod-bench suite --url http://127.0.0.1:<baseline-port> --model spark --label vllm-baseline \
  --temperatures 0,0.6 --gsm8k-dataset "$DS" --out-dir "$R/vllm"
#    … stop the baseline; nvidia-smi lists no compute app …

# 2. The candidate: sparkplug, alone on the GPU, with SPARKPLUG_MAX_CONCURRENCY=16 in sparkplug.env. With fewer slots
#    G-B16 and G-I1 cannot be judged, and --gate ends with 4.
systemctl start sparkplug
prod-bench suite --url http://127.0.0.1:8000 --label sparkplug \
  --temperatures 0,0.6 --gsm8k-dataset "$DS" --gsm8k-baseline "$R/vllm/gsm8k.jsonl" \
  --out-dir "$R/sparkplug" --gate

# 3. The comparison: per-setting win / parity / regression, paired GSM8K, Needle, the gates.
prod-bench compare --baseline "$R/vllm" --candidate "$R/sparkplug" \
  --out-md "$R/compare.md" --out-json "$R/compare.json"
```

**The artifact of the candidate** has to be one of recipe `w25-int4-mxfp8` (§2, with `--w25`): the baseline has those weights,
and the gates of speed were set on them ([SPEC.md](SPEC.md) §10). On the default recipe the suite measures the same and
judges only G-I1 and G-A2.

**Pairing.** G-Q1 pairs against the baseline's per-item results. Pairing against the same-session
control (as above) is the study's G3 practice. The baseline's reference rows (289 / 300 correct
`[MEASURED: <baseline-run>/evidence/gsm.jsonl]`) work as well: `--gsm8k-baseline <copy of gsm.jsonl>`.
That file is not part of this repository, so archive a copy with the results.

**Drift.** For a stronger result, run the order both ways (A B B A) and compare each candidate run
with its neighbouring control.

Check that the two sides are comparable before reading the numbers:

1. **Prompt rendering.** Both servers must report 5,633 prompt tokens for the bench prompt. prod-bench
   checks this and marks a setting *not comparable* otherwise. A different count means a different
   chat template or reasoning setting: sparkplug renders `reasoning_effort` `high` unless the request
   sets it.
2. **Exact token counts.** Every stream must emit 256 tokens. prod-bench asks for `ignore_eos`, and both servers
   honour it. A stream that ends early all the same is flagged, and that setting isn't comparable.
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

**Before upgrading**, record the running version and `git_sha` from `sparkplug_build_info` on `/metrics`,
the artifact path and its `artifact_uuid` from `/v1/models`. Keep that artifact and its known answers together.
Save a private copy of any environment file, configuration, unit or drop-in you plan to change.
Use `install` to replace the running binary safely.

```sh
install -m 0755 /opt/sparkplug/bin/sparkplug /opt/sparkplug/bin/sparkplug.prev
install -m 0755 target/release/sparkplug /opt/sparkplug/bin/sparkplug
systemctl restart sparkplug
```

**New artifact.** Install it under a new name (§3), point `SPARKPLUG_MODEL` at
it and restart. `artifact_uuid` in `/v1/models` confirms which one is served. Keep the old artifact
until the new one has passed its gates.

**Rollback.** Capture `systemctl status sparkplug` and `journalctl -u sparkplug -b` before stopping retries.

```sh
systemctl stop sparkplug
install -m 0755 /opt/sparkplug/bin/sparkplug.prev /opt/sparkplug/bin/sparkplug
```

Restore the matching artifact path, known answers and any changed settings. If you restored a unit or drop-in,
run `systemctl daemon-reload`. A manual start also counts against the start limit. Once the cause is fixed,
clear the counter once and start the restored release.

```sh
systemctl reset-failed sparkplug
systemctl start sparkplug
```

Check that `/healthz` says `"status": "ready"`, then compare the running `git_sha` and `artifact_uuid`
with the values you recorded. An automatic reset at every start would defeat the limit.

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
| slow starts after copying the artifact, with another residency than `device` | the copy left small folios: drop its page cache once (§3) |
| `/healthz` says `draining` | a stop or restart is in progress |
| conversations start over after a restart | the log says what the stop did not save and why; `SparkplugSsdCacheNotSaving`: is there room on the drive and in the budget (§6, "a full drive")? |
| prod-bench: *not comparable* | the report's protocol notes: an early EOS, or a prompt-token count that isn't 5,633 |

## 11. Soak: will it last?

[`deploy/soak/soak.py`](../deploy/soak/soak.py) runs a server under mixed traffic while things go wrong around it, and
holds it to gate G-S1 ([SPEC.md](SPEC.md)): no error, no broken invariant, no memory beyond the start-up plan, no loss
of speed. Run it after an upgrade of the binary, the driver or the kernel, on a machine that does nothing else:

```sh
systemctl stop sparkplug
deploy/soak/soak.py /var/lib/sparkplug/nemochonk-nano.splug --sparkplug /opt/sparkplug/bin/sparkplug --out soak
```

It needs Python 3.9 and nothing else, starts servers of its own on a free port, and takes 30 minutes and about two for
what comes after. What stands behind `--` goes to `serve`; give it the flags of the service. Its servers do not get the
`SPARKPLUG_*` variables of your shell, and a key goes there too: `-- --api-key KEY`. `--minutes 5` with a tiny
model is the version for a machine without a GPU; `tools/ci/ci.sh soak` runs it.

- **The clients** are those of `sparkplug bench --suite soak`: conversations of every shape whose answers are
  checked. Beside them others send half a request, leave in the middle of an answer, or stop reading.
- **What goes wrong meanwhile**: the trace collector is out of reach, takes connections and never answers, answers 503,
  and is back.
- **The full disk** comes when the clients have left, because a busy server saves nothing: the disk takes no more
  bytes when conversations are to be saved. They have to be answered all the same. Without `--disk` "full" means that
  every write of the server to a file fails, after which it saves nothing until the restart. With `--disk DIR`, the root
  of a file system that nobody else uses and that has 17 GiB free, the soak puts the SSD prefix cache there and fills it
  to the last byte. When it has room again the server has to save by itself what it could not. As root, an image makes one:
  `truncate -s 20G soak.img && mkfs.ext4 -q soak.img && mount -o loop soak.img /mnt`. (Not done here for want of root: the
  figures below are from a FUSE file system of that size.)
- **The restarts**: a drain with a conversation in every slot, half of them in the middle of an answer, and a SIGKILL.
  Both times the conversations have to go on: the same answers as before, and their prompts from the SSD.
- **What it looks at**: the clients' errors and invariants, `/healthz` and `/metrics` every few seconds, the committed
  and anonymous memory of the process against the plan and between the two halves, the machine's available memory, the
  speed of the last sixth against the first (2 % at most, judged on a device and from 30 minutes on), the
  self-checks, the traces that arrive in the end, exit codes, and panics in the logs.

Each line of the output is one check with its figures. The exit code is 0 if all held, 1 if one did not, and 2 if there
was no soak: a wrong argument, known answers that could not be recorded, or a server that did not start. Ctrl-C and
SIGTERM end it with 128 and the number of the signal; its servers are gone then. `--out` has `soak.json` with the
verdicts (after a signal, those until then), `samples.jsonl` with the memory and cache series over time, `bench.json`
with the clients' report, and each server's log. After a failed soak its SSD prefix cache stays, and the last line says
where.

**What five minutes on the CPU gave** `[MEASURED-CPU: --minutes 5, a tiny model, a debug build, on a DGX Spark that was
busy with other work]`: no error in 31,776 requests with 485,557 tokens, beside 560 clients that left or stopped reading,
and none of 190,642 invariants broken. All 13 self-checks passed. The server's anonymous memory grew by 53 MiB, all of it
in the first half: over the second it was 32 MiB less. A full disk cost nobody an answer. After the restart and after the
kill the four conversations that had an answer got the same again, and all eight had their prompts from the SSD but for the
last token. In a run of 24 s with `--disk`, on a file system of 20 GiB, the server refused six saves while that was full to
the last byte, answered all the same, and had saved everything 30 s after there was room. **This script's 30 minutes on
a device are still to be done.**

**What the clients alone gave in 30 minutes on a device** `[MEASURED: 2026-12-25, sparkplug bench --suite soak --duration 1800
--gate, recipe mxfp4, default flags; other programs compiled from minute 6 to 14]`: no error in 19,446 requests with 224,123 tokens,
none of 568,687 invariants broken, and none of 18,646 repeated answers different. Anonymous memory grew by 129 MiB, 119 of them for
step graphs (§7), and by 38 MiB over the second half. **Gate G-S1 failed all the same, on its clause on speed**: the last five minutes
had 130.9 tok/s and the first 119.1, 9.9 % more. The engine did not become faster: it made 24.3 steps a second at first and 24.2 at
last. The clients ask as fast as they are answered, so no two windows hold the same work, and from the third on they went from 125.6
to 130.9 tok/s. A limit of 2 % does not tell a slower engine from other work.

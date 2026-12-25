# Watching a sparkplug server

`GET /metrics` serves Prometheus text, and an OTLP collector can receive a trace of each request
([ADR-007](../../docs/ADRs/ADR-007-telemetry.md)). This directory has what reads them:

| File | What it is |
|---|---|
| [`grafana/sparkplug.json`](grafana/sparkplug.json) | A Grafana dashboard for one server at a time |
| [`prometheus/sparkplug.rules.yml`](prometheus/sparkplug.rules.yml) | Alert rules |

## Set up

**Prometheus.** `/metrics` needs no API key. The rules expect the job name `sparkplug`:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: sparkplug
    scrape_interval: 15s
    static_configs:
      - targets: ["127.0.0.1:8000"]
rule_files:
  - sparkplug.rules.yml
```

`promtool check rules sparkplug.rules.yml` before a reload costs nothing.

**Grafana.** Dashboards → New → Import, and choose the JSON file; or put it in a provisioned folder. Pick the
Prometheus data source and the server at the top. Set the data source's scrape interval to that of the job: the
rates follow it.

**Traces.** Run a collector on the same machine and start the server with `--otlp-endpoint 127.0.0.1:4318` (OTLP over
HTTP with JSON). A request that carries a `traceparent` header joins its caller's trace.

## Reading the decode panels

- **Compare steps of one shape.** A step's time depends on the slots that decode together (`streams`), the drafts
  in the window (`k`) and little else. More load moves every unlabelled step metric without anything being slower.
  The table "Steps by shape" and `sparkplug_decode_step_by_shape_seconds` keep the shapes apart.
- **When a draft pays.** One more draft per slot makes the step longer, so it has to be right often enough. On the GB10
  the first one pays from this acceptance on, and a second one if it is right as often as the first
  ([ADR-003](../../docs/ADRs/ADR-003-strict-c1-v1-fifo.md#what-a-row-is-worth), December 2026):

  | Streams | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | First draft | 0.10 | 0.28 | 0.29 | 0.30 | 0.37 | 0.38 | 0.40 | 0.39 |
  | Second draft | 0.45 | 0.46 | 0.60 | 0.62 | 0.62 | 0.71 | 0.70 | 0.71 |

  The panel "MTP drafts accepted, by position" counts a second draft only if the first was right too: where 0.71 of the
  first ones are right and 0.56 of the second ones behind them, it shows 0.71 and 0.40. The engine works this out for
  each step and makes as many drafts as pay, up to `--mtp-k`, so `k` moves with the text and the load.
- **Live and final counts.** `sparkplug_generation_tokens_total` takes a request's tokens when it ends. The panel
  "Tokens per second" reads `sparkplug_decode_tokens_total` instead, which moves with every step.
- **Quantiles are estimates** from buckets. Between 5 and 150 ms no step bucket is wider than a tenth of its lower
  bound. The mean is exact, and `SparkplugStepSlower` uses it.

- **Why a stream stands still.** The row "Smoothness" divides the time that streams lost in long pauses by what the engine
  did meanwhile ([API_AND_CLI.md](../../docs/API_AND_CLI.md) §6.8). `prompt`: lower `--interleaved-prefill-rows`.
  `restore_ssd`: a larger `--ram-tier`. `client`: not the server's to change. The counters are made at each scrape from the
  last 16,384 spans, so keep the interval at 15 s.

- **Smooth for one, uneven for eight.** The panels by number of streams use the classes 1, 2, 4, 8 and 16 (at most so many).
  With drafts, a slowest stream at 0.8 of the median one is no fault: its text was harder to guess.

- **Prompts are read again.** The row "Lost prompt tokens" divides what was read by why. `evicted_slot`: more slots, a
  `--ram-tier`, or a hint of the client that says which conversations to keep
  ([API_AND_CLI.md](../../docs/API_AND_CLI.md) §6.1). `evicted_ram`: a larger tier, or `--ssd-cache`. `evicted_ssd`: a
  larger `--ssd-cache-budget`. `differs`: the clients change the beginning of their prompts, a date or a list of tools
  perhaps; the records of the requests say at which token. A new conversation behind a system prompt that others have
  too is `differs` as well: nothing is wrong with that. `no_checkpoint` of a few dozen tokens for each request is
  normal.

- **Slower than yesterday.** The row "Against the day before" holds an hour against the same hour a day earlier, at the same
  number of streams and drafts, so a busier day does not look like a slower server. It goes back as far as Prometheus keeps
  its data. A step that is slower at its shape is the machine's doing or the text's (a longer context); pauses that
  are longer while steps are not come from what arrives meanwhile, which the row "Smoothness" divides.

## Alerts

Critical: nobody is served. Warning: clients notice. Info: worth a look.

| Alert | Severity | What to do |
|---|---|---|
| `SparkplugDown` | critical | `systemctl status sparkplug`, then its journal. The exit codes are in [OPS_DEPLOY.md](../../docs/OPS_DEPLOY.md). |
| `SparkplugEngineFailed` | critical | Read the reason in the log. The server ends itself with exit code 9 and its supervisor starts it again; if the alert stays, restart it by hand. |
| `SparkplugEngineStuck` | critical | Look for a hung device with `nvidia-smi` and `dmesg`, then restart. A server with `--stall-timeout` (120 s on a GPU) ends itself before this alert. |
| `SparkplugRestarts` | warning | The journal has how each run ended. A signal 9 is the kernel's, for want of memory; exit code 9 is the server's own, and its last line says why. A restart shows only if the server had something to do since the one before. |
| `SparkplugRejecting` | warning | Fewer clients, more slots (`--max-concurrency`) or a longer queue (`--queue-capacity`). If `sparkplug_memory_refused_total` grows, the machine is short of memory. |
| `SparkplugBacklog` | info | As above, before clients are turned away. |
| `SparkplugStreamsStall` | warning | See "One prefill pass". Running streams wait for each pass of a long prompt; lower `--interleaved-prefill-rows`. (`--max-prefill-rows` bounds the passes while nobody decodes.) |
| `SparkplugRequestsFailed` | warning | Read the reason in the log. If `sparkplug_numeric_faults_total` grew and the self-check still passes, look for what these requests have in common ([OPS_DEPLOY.md](../../docs/OPS_DEPLOY.md) §6). |
| `SparkplugStepSlower` | warning | Look at the shape it names in "Steps by shape". Longer contexts, other load on the machine and a lower clock come before a slower build. |
| `SparkplugDraftsRejected` | warning | Try the same prompts with `x_mtp_k` 0 and 2. If the text is not to blame, the drafter is broken. |
| `SparkplugLowMemory` | warning | Find what else uses the unified memory; `--max-context` and `--max-concurrency` set the KV space. |
| `SparkplugMemoryGrows` | warning | Restart it before the machine runs out, and keep the metrics: a server on a GPU takes all its memory at the start, but for its step graphs, which the alert leaves out. |
| `SparkplugSelfCheckOverdue` | warning | `curl -X POST` its `/selfcheck`, with `-H "Authorization: Bearer KEY"` if it has an API key. If the answer comes, the server was busy; if it does not, the engine hangs. |
| `SparkplugNoKnownAnswers` | info | Record them once ([OPS_DEPLOY.md](../../docs/OPS_DEPLOY.md) §6). Without them a server that computes nonsense goes on. |
| `SparkplugSsdCacheNotSaving` | info | Make room on the drive (16 GiB have to stay free) or raise `--ssd-cache-budget`: saving goes on by itself within 30 s. If `writes_disabled` is 1, a write failed or the start found no room at all, and it takes a restart. |
| `SparkplugHeadScreenWrong` | warning | Serve with `--no-head-screen` and keep the prompt. The audit looks at every 128th screened step; `--head-audit N` changes that, and 0 turns it off, this alert with it. |
| `SparkplugRecordsLost` | info | The disk of `--trace-out` or the trace exporter is too slow. Serving is not affected. |
| `SparkplugTracesLost` | info | The collector's address and its own log. Serving is not affected. |

`SparkplugStepSlower` compares the last hour with the 24 hours before it, for each shape by itself. It needs a
thousand steps of the shape in the hour and any in the day before, and it falls silent once the slow steps have
become the day before.

## Changing a metric

`cargo test -p sparkplug-server --test metrics` runs a small engine and reads its `/metrics`. Every series, label and
label value that the dashboard or the rules name must be there, and every query must be one that can match. The test
is a check of names and labels, not a Prometheus: it does not say whether a threshold is right. `cargo test -p
sparkplug-cli --test deploy` looks for the same names on the page of `sparkplug serve`, which adds some of them.

`python3 -B -m unittest discover -s tests` checks the same files without a build: the names against the source, the
layout of the dashboard, the flags that the texts name. With `promtool` on the path, or named by `PROMTOOL`, it plays
the alerts through as well: each of them fires in a scenario of `tests/sparkplug.rules.test.yml`, beside servers that
come close and must not.
It refuses a query that picks a bucket by its bound, such as `le="1"`: Prometheus 3 stores that one as `le="1.0"`, and
Prometheus 2 as it stands.

`python3 -B deploy/validate.py` takes a second and looks at all of `deploy/`: whether the program that a file is for can
read it, and whether the source has the flags, variables, series, labels and endpoints that it names. It ends with
`nothing is wrong`, or says what is and where.

Edit the dashboard in Grafana, export it with "Export for sharing externally" off, and replace the file.
